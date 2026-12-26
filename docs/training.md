# 学習と評価

## 実行

展開してこのディレクトリへ移動します。既存のPyTorch環境を利用できます。新規環境なら python -m pip install -r requirements.txt を実行します。CUDA利用時は利用中のGPUに対応したPyTorch環境が必要です。

CPUで少数局を試す例です。出力には未使用の名前を指定してください。

```powershell
python train_policy.py --games 4 --seed 5 --card-embedding --value-baseline --candidate-features h2 --depth 3 --output pt/test.pt
python compare.py pt/test.pt checkpoints/opponents/policy1000000_I_G_3l.pt --pairs 2
python train_pool.py --device cpu --workers 2 --games 4 --batch-size 2 --depth 3 --self-rate 0.75 --output pt/mix_test.pt
```

普段の設定に近い混合学習例です。train_pool.py の既定の固定相手2本を同梱しています。--opponents で差し替えられます。

```powershell
python train_pool.py --device cuda --workers 6 --games 500000 --batch-size 32 --train-chunk 512 --depth 3 --self-rate 0.75 --output pt/run01.pt
```

--load は方策と保存済みの価値重みを復元し、Adamを新規作成します。深さ、入力形式などを保存時に合わせてください。単一モデルのCPU対戦・GPU更新には train_cpu_rollout.py --device cuda を使用できます。入力監査の出力は維持し、Advisor画面との照合用CLIは除外しました。既存の学習CLI引数の変更はありません。

## YAML 設定を使う場合

`train.py` は混合対戦の入口です。設定を指定しなければ `train_pool.py` と同じ
学習パラメーターを使い、実行結果を別のディレクトリに保存します。

```powershell
python train.py --config configs/train.yaml --config configs/simulator.yaml --games 4096
python tools/benchmark.py --device cpu --workers 2 --games 64 --batch-size 32
```

複数の YAML は後に指定したファイルを優先します。学習パラメーターは CLI が優先され、
シミュレーターや計測の設定は既存の WB_ 環境変数が優先されます。
`configs/model.yaml` はモデル部分だけの設定です。指定できる項目は
[config.py](../wb/training/config.py) の OPTIONS と ENV にあります。

保存済みの `config.yaml` を再指定すると同じ設定で新しい実行を開始できます。
重みから再開するにはさらに `--load` を指定します。別環境に移す際は設定中の
デッキと対戦相手の絶対パスを確認してください。ワーカー計測を有効にした場合は
`python tools/analyze_profile.py profiles` で自分の計測結果を集計できます。

## カード表現とリーサル蒸留

`train.py` のカード表現と補助損失は独立して選べます。同じ初期重み・seed・融合方式・学習局数を使い、まず `--card-encoder off`（既定）、`static`、`shared` の差を調べます。次に同じ構成で `--lethal-data` の有無を比較します。既存モデルから移行する場合、`--load` は追加経路を初期出力ゼロで開始します。保存済みの方式は自動復元し、`static` から `shared` への拡張にも対応します。

```powershell
python tools/collect_lethal.py --model checkpoints/opponents/policy1000000_I_G_3l.pt --seed 20000000 --games 16 --nodes 12 --output runs/lethal.pt
python train.py --config configs/train.yaml --config configs/phase2.yaml --load checkpoints/opponents/policy1000000_I_G_3l.pt --device cpu --workers 2 --games 32 --batch-size 8 --lethal-data runs/lethal.pt --state-every 16
python compare.py checkpoints/opponents/policy1000000_I_G_3l.pt runs/<実行名>/checkpoints/final.pt --seed 11000000 --pairs 100 --measure-lethal --report runs/held-out.json
```

### 教師データの作り方

- 既定は実験体ウィッチ同士で、両席が最大確率の手を選びます。`--deck` で両席のデッキを変更できます。学習・教師収集・評価の seed 範囲は分けてください。回帰評価用の 10000000〜10000099 は収集コマンドで除外します。
- マリガン後、相手体力が `--hp`（既定10）以下で合法手が2〜`--max-actions`（既定24）の局面が対象です。ターン終了を除く各初手に同じ探索上限（既定12ノード、深さ10、時間制限なし）を与えます。非公開の手札・山札や乱数に依存する分岐は探索から外します。
- 各ターンで最初に勝ち筋が見つかった局面から、初手別の手順を初期配札から再生します。Python版で検証し、C++版が有効なら両方で合法手と勝利を確認します。手順の途中も強制手を除いて保存します。同じ手順の接頭部分を共有する局面では確認できた次の手をまとめます。探索上限に達した局面だけから負例を作ることはありません。
- 出力は H2 入力、正解マスク、初期 seed、再生手順、探索条件などを含む `.pt` です。既存ファイルの上書きや教師0件での保存は行いません。教師が少ない場合は局数や `--nodes`、`--depth` を増やします。

### 学習と再開

教師は通常の対戦履歴から独立しています。更新ごとに最大 `--lethal-batch`（既定32）局面を重複なしで抽出し、勝ちが確認できた手の集合 W に対する `-log Σ(a∈W) π(a|s)` の局面平均を `--lethal-coef`（既定1.0）倍して勾配クリップ前に加えます。価値の教師は従来どおり対戦報酬です。ログの `lethal_nll` は係数を掛ける前の値です。係数0で補助損失を無効にできます。

YAML では `model.card_encoder` と `training.lethal_data`、`lethal_batch`、`lethal_coef` を使えます。再開時には教師ファイルの内容も照合します。移動後は同じファイルの新しいパスを `--lethal-data` で指定してください。抽出は学習 seed と更新番号で再現します。

評価には教師に含めていない配札を使い、`--measure-lethal` で両席の見逃し率と勝率を確認します。探索で手を変更した場合も比較するには別途 `--lethal after --lethal-ms 0` を指定します。

## 対戦相手と学習方式の比較

`train.py` の既定は一様抽選（`uniform`）と従来の終局報酬による方策勾配（`reinforce`）です。第3段階の設定を重ねると `pfsp`、`gae`、`--value-metrics` が有効になります。まず同じ初期モデル、デッキ、seed で次の4条件を順番に試すと、各変更の影響を比較できます。

| 条件 | 追加する引数 |
|---|---|
| 従来方式と予測誤差の計測 | `--value-metrics` |
| 固定相手の優先度だけ変更 | `--value-metrics --opponent-sampling pfsp` |
| さらに GAE を使用 | `--config configs/phase3.yaml` |
| 同じ対局で複数回更新 | `--config configs/phase3.yaml --algorithm ppo` |

基本コマンドと第2段階も組み合わせた例です。固定相手に過去世代や別の学習 seed のモデルを使う場合は `--opponents` に対象の重みをすべて列挙します。評価専用のモデルは抽選対象から外してください。

```powershell
python train.py --config configs/train.yaml --load checkpoints/opponents/policy1000000_I_G_3l.pt --device cpu --workers 2 --games 32 --batch-size 8 --value-metrics
python train.py --config configs/train.yaml --config configs/phase2.yaml --config configs/phase3.yaml --load checkpoints/opponents/policy1000000_I_G_3l.pt --device cpu --workers 2 --games 32 --batch-size 8 --algorithm ppo --ppo-epochs 3 --ppo-clip 0.2 --state-every 16
```

### 固定相手の抽選

`--self-rate` の枠を維持し、残りの固定戦だけに `--opponent-sampling` を適用します。一様方式は相手をシャッフルして一巡します。PFSP は完了済みバッチの相手別の先後合計から `((敗数 + 1) / (対局数 + 2))²` を計算し、合計1に正規化します。そこへ `--pfsp-uniform`（既定0.2）の割合で一様抽選を混ぜます。固定相手 N 本なら各相手の抽選確率は最低 0.2/N です。短い実行では一度も選ばれない相手が出ることがあります。各相手に対して学習側の先後を交互に割り当てます。

設定名は `self_play.opponent_sampling` と `self_play.pfsp_uniform` です。終了時に相手別の勝数・対局数と、PFSP で次の固定戦を抽選する際の確率が表示されます。

### 価値予測と方策の更新

- `--algorithm gae` では、対局・席ごとに最後の意思決定の目標を終局報酬とし、前へ順に `目標 = (1−λ) × 次の価値予測 + λ × 次の目標` を計算します。割引率は1です。次の決定は同じ席のものを使い、ターン内の連続行動や固定相手戦でも符号は反転しません。`--gae-lambda` は既定0.95で、1なら目標はすべて終局報酬です。
- `--algorithm ppo` は GAE と更新前の価値予測を固定し、同じバッチで `--ppo-epochs` 回（既定3）Adam を更新します。抽選時に保存した選択手の対数確率を使います。階層型融合では融合元と素材集合を含む同時確率です。`--ppo-clip`（既定0.2）は新旧の確率比に適用する幅です。勾配ノルムには従来の `--policy-clip` と `--value-clip` を使います。リーサル教師は更新ごとに抽出し、エントロピー係数は対局バッチごとに1回調整します。
- `--value-metrics` はマリガン、1〜3、4〜6、7ターン以降に分けて、更新前の価値予測と手番側の終局報酬の平均二乗誤差（MSE）・平均絶対誤差（MAE）・件数を集計します。強制手や固定相手の手は学習集計に入りません。
- GAE、PPO、価値計測のいずれかが有効な場合、全対局の収集を終えてから学習します。先行逆伝播を停止し、GAE・PPO は FP32 で合法手を展開して計算します。メモリーが不足する場合は `--train-chunk` を小さくします。
- 実行先の `metrics.jsonl` にバッチごとの累計局数・累計更新数・判断数・経過秒数と、指定時に `value_errors` を保存します。PPO の `epochs` は各更新直前の近似 KL と確率比が範囲外だった割合です。最初の更新では両方がほぼゼロになります。再開は対局バッチ境界で行い、再開先の計測は続きの分だけです。
- YAML の学習設定は `training.algorithm`、`gae_lambda`、`ppo_clip`、`ppo_epochs`、`value_metrics` です。局数をそろえた比較に加え、実時間をそろえた比較と複数の学習 seed での確認を推奨します。

### 異なるデッキでの評価

```powershell
python compare.py checkpoints/opponents/policy1000000_I_G_3l.pt runs/<実行名>/checkpoints/final.pt --deck data/decks/p1.json --other-deck data/decks/p2.json --pairs 100 --seed 12000000 --value-metrics --measure-lethal --report runs/matchups.json
```

`--other-deck` 指定時は1 seed でモデルの担当とデッキの先後を入れ替える4局、上記では合計400局です。省略時は従来どおり1 seed 2局です。対戦結果の `after_deck` と `first_deck` は `decks` の位置（0始まり）です。後者は先攻デッキを表します。異種対面のリーサル手順は、その対局と同じデッキ順で再生します。

JSON の `after.by_deck_and_seat` にデッキ・先後別の成績、`after.seed_win_rate_ci95` に seed 全体を単位に2,000回再抽出した勝率の95%区間を記録します。seed が1つなら区間は null です。少数の seed では区間も不安定です。`--value-metrics` は両モデルに保存済みの価値重みが必要です。学習と別の配札で `before.value_errors` と `after.value_errors` を比較できます。

## 融合の学習方式を比較する

同じ初期重み、デッキ、相手の割当、学習局数で通常方式と階層型をそれぞれ新規学習し、評価用の各配札について先後を交代して対戦させます。リーサル見逃し率も自動計測します。

```powershell
python tools/compare_fusion.py --device cpu --workers 2 --batch-size 8 --games 128 --pairs 20
python tools/compare_fusion.py --games 20000 --pairs 500 --seeds 0 1 2
```

2行目の例は既定の CUDA 設定で合計12万局の学習と3,000局の評価です。小規模な実行は動作確認向けです。学習が進む前は、通常方式が手札を大量に融合したり、階層型が一度も融合しなかったりします。勝率と合わせて選択率も確認してください。

- `--config` 省略時は `configs/train.yaml`。指定時はそのファイルを使用します。実験用の設定には `load` と `output` を含めないでください。`--deck` が学習・評価の両席に適用されます。既定は実験体ウィッチです。
- `--games` は1方式・1 seed の局数です。`--eval-seed`（既定11000000）から `--pairs` 個の配札を使います。学習用の乱数とは別に設定します。
- `runs/fusion_*/summary.json` に seed ごとの学習時間、局/秒、先後別勝数、融合の機会・回数・消費枚数・複数枚融合、リーサル見逃し率が入ります。学習時間にはワーカー起動と保存を含みます。
- 各 seed の `flat/` と `hierarchical/` 配下に通常の学習結果、`evaluation.json` に対戦ごとの勝敗とリーサルを逃した局面を保存します。`before` が通常方式、`after` が階層型です。
- 階層型は単体素材の点数の平均で集合を評価します。抽選では複数枚も選びますが、最大確率を取る評価時には単体が優先されます。通常方式が引き続き既定です。

## モデルのリーサル見逃しを測る

```powershell
python compare.py checkpoints/opponents/policy1000000_I_G_3l.pt checkpoints/opponents/policy1000000_I_G_3l_repo2.pt --pairs 100 --measure-lethal --report runs/diagnostics.json
```

`--measure-lethal` は指し手に介入しません。両者が最大確率の手を選び、マリガンを除く複数選択肢のある局面で相手の体力が `--lethal-hp`（既定10）以下なら、別途探索します。既定で64ノード、深さ10、計測時は時間制限なし。変更には `--lethal-nodes`、`--lethal-depth`、`--lethal-ms` を使用します。手を強制する従来の `--lethal after` 等とは併用できません。

1ターンにつき最初に見つかった確定手順を初期配札から再生検証し、そのターン中に勝てなかった場合を1件とします。別の手順で勝った場合は成功です。`miss_rate` は見逃し数を発見ターン数で割った値です。未発見は分母から除き、発見が0件なら値は null です。探索上限・未知分岐があるため、すべての勝ち筋の見逃し率とは限りません。

`--report` は新しいJSONファイルに保存します。単独指定でも勝敗・融合を集計できます。`misses` の seat、step、手札と盤面の位置は0始まりです。`fusion.selection_rate` は融合可能時に実際に選択した比率、`mean_probability` は同じ局面で融合全体に割り当てた確率の平均です。

## 同じ学習を途中から再開する

`train.py` は既定で10,000局ごとの境界を越えたバッチ終了時と学習終了時に、再開用の状態を保存します。間隔は `--state-every` または YAML の `training.state_every` で指定できます。0なら終了時のみです。保存中に中断しても直前の完成ファイルが残ります。

```powershell
python train.py --config configs/train.yaml --device cpu --workers 1 --batch-size 8 --games 64 --state-every 32
python train.py --resume runs/<初回の実行名>/checkpoints/resume_00000032.pt
python train.py --resume runs/<初回の実行名>/checkpoints/resume.pt --games 128
```

- 中間状態からは以前の目標局数まで、完了時の `resume.pt` からは `--games` で指定した**累計局数**まで続けます。再開先には新しい実行ディレクトリを使います。直前の未保存バッチは再実行します。
- 方策・価値・Adam、エントロピー係数、更新数、局番号、Python・NumPy・Torchの乱数状態、対戦相手の未消化の抽選と先後、対戦相手別集計を復元します。ワーカーの乱数は従来どおりseedとジョブ先頭の累計局番号から決まります。ログや計測時間は実行ごとに集計します。
- 保存設定を自動で使います。入力スキーマ、デッキと固定モデルの内容・順序、バッチサイズ、推論方式などが異なる場合は停止します。ファイル移動時は同じ内容の `--p1`、`--p2`、`--opponents` を指定できます。ログ付き実行の再開時は、新しい実行先の `play.log` に続きを保存します。
- 同じ目標局数の中間状態からの再開と、完了後の局数延長では最後の対戦相手のシャッフルやバッチの切れ目が異なる場合があります。GPU並列処理やバージョン差による丸めの違いもあり、全環境でのビット一致は保証しません。
- `final.pt` と `weights_*.pt` は従来どおり推論・`--load` 用です。モデルを別の学習条件へ移すときは `--load` を使います。`--resume` と `--load`、`--before` は併用できません。

## 第4段階　自ターンのビーム探索

```powershell
python compare.py checkpoints/opponents/policy1000000_I_G_3l.pt checkpoints/opponents/policy1000000_I_G_3l.pt --beam after --pairs 10 --seed 27100000 --measure-lethal --report runs/beam.json
```

`--beam before|after|both` で指定した側には価値重みが必要です。既定は off。開始ターン5、ビーム幅3、各局面の方策上位3手にターン終了とリーダー攻撃を追加し、最大6手＋終了、1決定あたり48ノードです。`--beam-turn`、`--beam-width`、`--beam-branch`、`--beam-depth`、`--beam-nodes` で変更できます。

相手手札と双方の山札は枚数だけ残し、乱数や非公開情報が必要な分岐を除外します。終了時の効果を処理して相手のターン開始前に止め、手番側の既存の価値予測に経路の対数確率の0.04倍を加算します。専用の終端価値を学習したモデルではないため、評価値は近似です。通常初手で完了する経路と比較し、差が `--beam-margin`（既定0.02）を超えたら初手だけ変更し、その後は再探索します。比較できない場合は元の方策に戻します。確定勝利は優先して最後まで実行します。`--lethal` 併用時は確定探索が先です。JSONの beam に探索回数、変更回数、除外分岐、p95時間を記録します。

## 第5段階　融合素材の枚数

```powershell
python train.py --config configs/train.yaml --config configs/phase5.yaml --load checkpoints/opponents/policy1000000_I_G_3l.pt --games 1024
```

`--fusion-count` は階層型融合を有効化し、融合元ごとの確率を「枚数の確率 × その枚数での素材集合の条件付き確率」に分けます。局面と融合元から1〜8枚を採点し、選べない枚数を除外します。枚数ヘッドは初期状態で1枚に +1 のバイアスを持ちます。導入時に融合の選択分布が変わるため、追加前後を同一 seed で比較してください。枚数は保存した重みから自動復元します。

既存の `--hierarchical-fusion` 単独では従来の計算を維持します。枚数学習では全合法部分集合に展開して正規化するため、候補の多い局面でメモリ使用量が増えます。`compare.py --report` の複数枚融合数と勝率の両方を確認してください。

## 第6段階　手札・盤面と候補手の Attention

```powershell
python train.py --config configs/train.yaml --config configs/phase5.yaml --config configs/phase6.yaml --load checkpoints/opponents/policy1000000_I_G_3l.pt --algorithm ppo --games 1024
```

`--card-encoder transformer` は自分の手札9枠と双方の場20枠をゾーン別に区別します。空き枠をマスクし、常に有効な集約トークンを加えた32次元・4ヘッドのTransformerを1層使います。方策と価値が局面表現を共有し、候補手をクエリにした交差注意を方策に加えます。従来の H2 入力はそのまま残ります。

旧モデル、static、shared から追加できます。追加部分の出力をゼロ初期化するため、エンコーダーだけを変更した直後は従来の予測を維持します。第5段階を外して単独で比較する場合は `configs/phase5.yaml` を省き、枚数ヘッドのないモデルを読み込みます。保存済みのヘッドは自動復元されます。メモリに余裕がない場合は `--train-chunk` を小さくしてください。

## 第7段階　探索の蒸留と世代別の自己対戦

### 1回だけ学習する

次の例は同梱のAから教師を作り、第5・6段階の機能を付けたモデルをCPUで学習します。学習済みモデルを使う場合は `$model` を価値重み付きの H2 チェックポイントに変更します。

```powershell
$model = "checkpoints/opponents/policy1000000_I_G_3l.pt"
python tools/collect_search.py --model $model --games 16 --seed 30000000 --output runs/search.pt
python train.py --config configs/train.yaml --config configs/phase5.yaml --config configs/phase6.yaml --config configs/phase7.yaml --load $model --search-data runs/search.pt --device cpu --workers 2 --batch-size 8 --games 32 --state-every 16
```

教師の生成では通常の最大確率の手で自己対戦を続け、各局面を複製して第4段階の探索を行います。既定は5ターン目から、48ノード、評価差0.02超で、`--turn`、`--nodes`、`--margin` で調整できます。初期 seed とそれまでの手順から別の Python 環境で再生し、C++ ライブラリがあればそちらでも検証します。再生できない場合や教師が0件の場合は停止します。出力には新規のファイル名を指定してください。

| 教師にする初手 | 検証内容 | 損失の重み |
|---|---|---:|
| 自ターン内の確定勝利 | 最終手で実際に勝つ。各ターン最初の1件まで | 1 |
| 盤面評価の改善 | 通常の初手を変更し、合法にターンを終え、探索スコア差が閾値を超える。勝敗は未確定 | 0.25 |

確定勝利だけで比較するには生成時に `--wins-only` を指定します。訓練時は `--search-data` を指定した場合だけ、各更新で最大 `--search-batch` 局面（既定32）の重み付き負の対数尤度を平均し、`--search-coef`（既定0.5）を掛けて方策側の損失に加えます。ログの `search_weighted_nll` は係数を掛ける前の値です。探索結果を自己対戦の行動履歴や価値の正解に混ぜません。第2段階の `--lethal-data` とは形式と抽選を分けています。再開時に教師ファイルの内容が変わっていると停止します。

### 教師を更新しながら学習する

```powershell
python tools/selfplay_search.py --model runs/your_run/checkpoints/final.pt --output runs/league01 --rounds 2 --collect-games 32 --games 4096 --pairs 512 --device cuda
```

- 入力は H2、8次元埋め込み、隠れ層64×3、価値重み付きです。保存済みのモデル構造を引き継ぐため、枚数学習・Transformer を使う場合は上の学習で得た `final.pt` を指定します。CPUなら `--device cpu --workers 2 --batch-size 8` を指定できます。
- 各世代で現在の基準モデルから教師を再収集し、同じ重みから新しいAdamで学習します。既定で自己対戦75%、残りはA・基準モデル・直近2候補を対象にPFSPで抽選し、PPOを2エポック実行します。教師生成・学習・評価は世代をまたいでも別々のseed範囲です。
- 評価は探索を無効にし、同一seedで先後を交換します。128ペア以上かつseed単位のブートストラップ95%信頼区間の下限が50%を超えた場合に候補を採用します。この閾値は運用上の初期設定です。複数世代から選抜したモデルの実力は別途未使用のseedと相手で評価してください。
- 新規出力先の `round_NNN/` に `teacher.pt`、`train/`、`candidate.pt`、`comparison.json` を保存します。採否は `rounds.json`、完走時の基準モデルは `best.pt` です。採用がなければ最初のモデルを維持します。
