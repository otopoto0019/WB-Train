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
