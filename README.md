# WB Train · Rev17 学習単独版

Rev17の学習側はRev14一式から変更がないため、その学習実装を使用。Advisor、画像認識、過去の検証素材は不要です。engine/ はカード効果です。既存の入力スキーマ算出に使う5ファイルは維持しています。

## 第11弾のローテーション

[Deck Portal のカード一覧](https://shadowverse-wb.com/ja/deck/cardslist/?battle_format=1) に基づき、第11弾「トゥインクル・スノーフェスタ」全78枚を追加し、第5弾「花酔遊戯」全76枚を除外しました。デッキに採用できるのはベーシック、第6〜11弾と「ストームブラスト」の計518枚です。「暗闘のニンジャマスター」は個別データの `is_include_rotation` が false のため、「密やかな侵入」で場に出すカードとして扱います。

Python版は `pool.zip`、単体C++版は `native/sim` の組み込み定義を参照します。以前のビルドを使っている場合は再ビルドしてください。`python -m unittest test_snow_festa test_simulator` でデッキ検証、代表的なカード効果、両実装の対戦結果を確認できます。

`vocabulary.json` はカードIDを学習用の番号順に並べたものです。第10弾時点から継続するカードの番号と、H2の履歴625列を維持しています。625番以降にはプレイされないクレストと信仰の効果だけを割り当てています。同梱の旧モデルを `compare.py` や `train_policy.py --load` で読み込むと、新しいカードの埋め込みと対応する履歴列の重みをゼロで初期化します。

## 最初に読む部分

Python標準ライブラリだけで必要箇所を行番号付きで表示できます。表示内容は抜粋です。編集は表示された元ファイルに行います。

|コマンド|対象|
|---|---|
|python focus.py model|方策、Embedding、価値ネットワーク|
|python focus.py input|特徴量生成と候補手|
|python focus.py loss|バッチ損失、逆伝播、クリップ|
|python focus.py pool|混合学習の割り当て、収集|
|python focus.py cpu|CPU推論と第1層分割|

python focus.py model --export wb_model.py でPyTorchのみで動くモデル定義を新規出力します。単体版の変更は本体へ自動反映されません。語彙サイズは第11弾時点で638（padding込み）。カード集合や入力構造を変更したら再出力し、python -m unittest test_model で確認してください。

## 実行

展開してこのディレクトリへ移動します。既存のPyTorch環境を利用できます。新規環境なら python -m pip install -r requirements.txt を実行します。CUDA利用時は利用中のGPUに対応したPyTorch環境が必要です。

CPUで少数局を試す例です。出力には未使用の名前を指定してください。

```powershell
python train_policy.py --games 4 --seed 5 --card-embedding --value-baseline --candidate-features h2 --depth 3 --output pt/test.pt
python compare.py pt/test.pt pt/policy1000000_I_G_3l.pt --pairs 2
python train_pool.py --device cpu --workers 2 --games 4 --batch-size 2 --depth 3 --self-rate 0.75 --output pt/mix_test.pt
```

普段の設定に近い混合学習例です。train_pool.py の既定の固定相手2本を同梱しています。--opponents で差し替えられます。

```powershell
python train_pool.py --device cuda --workers 6 --games 500000 --batch-size 32 --train-chunk 512 --depth 3 --self-rate 0.75 --output pt/run01.pt
```

--load は方策と保存済みの価値重みを復元し、Adamを新規作成します。深さ、入力形式などを保存時に合わせてください。単一モデルのCPU対戦・GPU更新には train_cpu_rollout.py --device cuda を使用できます。入力監査の出力は維持し、Advisor画面との照合用CLIは除外しました。既存の学習CLI引数の変更はありません。

## 単体シミュレーター（C++17）

`native/sim` だけでビルドできます。Python、PyTorch、Cython、pool.zip は不要です。
カード定義と各効果は実行ファイルに組み込みます。Windows x64 で Zig 0.13 が PATH にある場合は、リポジトリ直下で次を実行します。

```powershell
./native/sim/build.ps1
0, 0 | ./build/wb_sim.exe 5 p1.json p2.json
```

CMake と C++17 コンパイラを使う場合は次の手順です。

```sh
cmake -S native/sim -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/wb_sim 5 p1.json p2.json
```

引数は乱数シード（符号なし64ビット）、先攻デッキ、後攻デッキです。デッキは同梱 JSON と同じ形式で、cards に40枚のIDを指定します。単体版はカードIDからクラスを判定します。
起動直後と各操作後に、手番、公開情報、合法手、報酬、終局フラグ、勝者を含む UTF-8 JSON を1行出力します。
標準入力には直前の actions の添字を0始まりで渡します。上の例は両者が初手をすべてキープします。done が true になったら入力を終了します。

共有ライブラリの C API は [api.h](native/sim/api.h) にあります。wb_create で対局を作り、wb_advance に初期状態では -1、以降は合法手の添字を渡します。手番、合法手数、勝者が固定長の WBFrame に入ります。最後に wb_free で破棄します。旧 wb_state と wb_step は廃止したため、共有ライブラリを再ビルドしてください。

wb_features は呼び出し元の連続 float32 配列に局面 1140 要素と合法手数 × 148 要素を書き込みます。容量は要素数で指定します。ログと旧モデルの公開状態は wb_snapshot が返すバイナリを次の取得または破棄までに読み取ってください。JSON 出力は単体 CLI の表示専用です。
各対局の乱数と状態は独立しています。同じハンドルへの呼び出しは直列化してください。失敗時は wb_error を確認してください。

- [simulator.hpp](native/sim/simulator.hpp) が初手交換、手番、観測と報酬を管理します。対局ルールは [battle.inc](native/sim/battle.inc) と [rules.inc](native/sim/rules.inc) が取り込む各ファイルにあります。
- [cards.inc](native/sim/cards.inc) と [constants.inc](native/sim/constants.inc) は同梱カードプールの固定データです。カード追加時はこれら、[vocab.inc](native/sim/vocab.inc) の語彙・対象分類と C++ の効果処理を更新し、再ビルドしてください。Python 版の変更は自動反映されません。

## 学習との接続

PyTorch 学習環境では次のコマンドで単体版と H2 特徴量拡張をまとめてビルドできます。Windows では Zig を requirements-native.txt から導入します。Linux では CMake と C++17 コンパイラが必要です。再ビルド時は学習プロセスを停止してください。

```powershell
python -m pip install -r requirements-native.txt
python build_native.py
$env:WB_SIMULATOR = 'cpp'
python -m unittest -v
```

- train_pool.py、train_cpu_rollout.py、GPU学習とCPU並列学習は共有ライブラリを自動検出します。WB_SIMULATOR=cpp は未ビルド時にエラーとし、python は参照実装、auto は自動選択です。
- Python 側の [native_env.py](native_env.py) は ctypes で C API を呼び出します。学習、特徴量の PyTorch 接続、対局ログの整形には引き続き Python を使います。rl_api.ShadowverseEnv、単局CPU学習、入力監査、リーサル探索には従来の Python 版を残しています。
- 幅1288の Embedding 付き H2 ワーカーはログなしの場合、中央推論とワーカー推論の両方で C++ シミュレーターから NumPy に直接書き込み、PyTorch とメモリを共有します。合法手が1つなら生成を省きます。WB_FEATURES=python で従来版に固定できます。Python シミュレーターで WB_FEATURES=cpp を指定した場合は _wb_features 拡張が必要です。
- python build_native.py --features-only で特徴量だけをビルドできます。--clean は現在の Python 用の拡張と単体版の成果物を取り除きます。通常ビルドでは旧 Cython 拡張も取り除きます。
- test_simulator は Python 版と全手の状態を比較します。WB_PARITY_GAMES で公開状態、WB_H2_GAMES で特徴量の比較局数を指定できます。未ビルド時には対象のテストがスキップされます。

## 推論方式の選択

train_pool.py と train_cpu_rollout.py は、WB_INFERENCE が未設定のとき各ワーカーの CPU で推論します。WB_INFERENCE=worker でも同じ動作になります。--rollout-jobs はワーカー推論でのみ有効です。

WB_INFERENCE=central を指定すると、親プロセスが全ワーカーの局面をモデルごとにまとめて採点します。train_pool.py は --device で指定したデバイスで推論し、train_cpu_rollout.py は CPU で推論して CUDA で更新します。中央推論では親の CPU で抽選し、固定相手の選択は学習から除外します。
推論方式によって抽選順が変わるため、同じ seed でも対局結果が異なる場合があります。

## 同一バッチ内の対局と逆伝播

CUDA 学習でバッチに2局以上あると、終局して報酬が確定した対局から専用の CUDA ストリームで逆伝播を始めます。CPU ワーカーは同じバッチの残りの対局を続けます。固定相手の選択は学習しません。全局の逆伝播が終わってから、勾配クリッピング、重み更新、エントロピー係数の調整をバッチごとに1回行います。

- 進捗の「先行逆伝播」は、最後の終局通知より前に逆伝播へ渡した対局数です。同時に全局が終わると0になります。実行時間の重なりを測る値ではありません。
- 中央推論は選択の各ラウンドで終局分を渡します。WB_INFERENCE=worker ではジョブ完了ごとに渡します。後者でワーカーが1つの場合、自動ジョブ数は最大2です。--rollout-jobs 1 で1ジョブに固定すると、全局が終わってから逆伝播します。
- --train-chunk と WB_MAX_ROWS は終局分ごとの逆伝播にも適用します。勾配の正規化には端数を含む実バッチ局数を使います。
- PowerShell で `$env:WB_OVERLAP = '0'` を設定すると従来の逐次処理に戻ります。既定値は 1 です。勾配の加算順やジョブ分割が変わるため、同じ seed でも学習結果が異なる場合があります。

WB_CPU_SHARED_MIB はジョブごとの共有領域（既定32 MiB）。Linuxで容量不足なら自動設定時のみ16 MiBへ縮小し、さらに不足すると通常通信を使用します。0で無効です。

混合worker推論では同じ相手と席をまとめて採点します。バッチの対戦内訳は維持しますが乱数の割当が変わります。WB_GROUP_MATCHES=0 で元の順序に戻せます。

WB_COMPRESS_FUSION=1 で64行以上の融合を含むworker転送を可逆圧縮します。既定は共有領域の不足時のみ試行します。展開は親CPUで行い、GPUへの転送量は変わりません。

WB_SHARE_FUSION=1 で通常方策のC++ H2 workerと学習において圧縮済み融合素材の第1層を共有します。単体行を基準に2枚目以降の位置別差分を加えます。丸め差とインデックス作成コストがあるため実験用です。

CUDAでは WB_PRECISION=fp32（既定）、tf32、bf16 を選択できます。bf16 は分割入力の学習時の方策と価値の順伝播に適用し、損失と統計はFP32です。WB_FUSED_ADAM=1 でCUDAのAdam更新を融合します。

WB_SPARSE_HISTORY=1 でCPU方策の分割第1層では履歴625列を非ゼロの局面・カード番号・値に圧縮して加算します。保存形式と転送形式は維持します。小バッチでは検索コストに注意してください。

## 融合を階層化する実験

`python train_pool.py --hierarchical-fusion --depth 3 --output pt/hier.pt` で開始します。既定は従来の全候補採点です。H2とカード埋め込みが必要です。保存した方式は --load と compare.py で復元します。

通常手は従来どおり採点します。融合は素材1枚の手だけをネットで採点し、その平均を融合元のスコアにします。融合全体の重みは各融合元の指数重みの平均です。融合元の中で各部分集合の素材スコアの平均をsoftmaxに渡し、条件付き確率を求めます。結合確率に対応するlogitsを元の合法手順に戻すため、抽選・損失・エントロピーは同じ分布を使います。argmaxは結合確率最大の手を選びます。

素材8枚の場合、融合元1枚のMLP採点は255行から8行になります。候補列挙と特徴量の転送は残ります。複数素材の相互作用を直接採点しないため方策の表現力と学習結果が変わります。実行時間、勝率、正規化エントロピーを従来方式と比較してください。モデルを直接呼ぶ場合は1局面ずつ渡します。複数局面をまとめる場合は split_logits に局面別の候補数を渡してください。

C++ ライブラリを再ビルドすると、train_pool のログなし H2 worker は64候補以上の局面で融合素材を1枚ずつ保持します。通常方策の全候補採点時にだけ復元します。wb_layout と wb_compact は融合元ごとの素材数と単体行を返します。

再ビルド後のC++ H2学習（train_pool、train_cpu_rollout、ログなし）では階層型の素材集合を列挙しません。素材数kごとに exp(score/k) の積和を動的計画法で計算し、枚数と素材を順に抽選します。学習時も同じ分布で選択手の対数確率とエントロピーを求めます。乱数の消費順は変わります。通常方策の相手、公開API、ログ、Python参照実装は全候補に対応する従来の経路です。

CPU worker の標準H2 MLPは線形層から出力までをTorchScriptでまとめて呼び出します。WB_SCRIPT_MLP=0 で従来の個別演算に戻せます。

WB_NATIVE_PREPARE=0 で H2 worker の入力整形をNumPyへ戻せます。既定では再ビルドされた共有ライブラリの wb_prepare が現在の共有Embeddingを直接参照し、218列の入力バッファに書き込みます。

## CUDA 実機での区間計測

CUDA版PyTorch、KinetoとCUPTIが使える環境で実行します。通常は無効です。下の例では最初の4更新を除いた8更新を記録します。既存の重みを保護するため未使用の出力名を指定してください。

```powershell
python build_native.py
$env:WB_SIMULATOR = "cpp"
$env:WB_CUDA_WARMUP = "4"
$env:WB_CUDA_PROFILE = "8"
python train_pool.py --device cuda --workers 6 --games 384 --batch-size 32 --train-chunk 512 --depth 3 --self-rate 0.75 --output pt/gpu_probe.pt
Remove-Item Env:WB_CUDA_PROFILE
```

出力先の隣に gpu_probe_cuda_ で始まるディレクトリができ、summary.json と Chrome形式の trace.json を保存します。トレース取得と書き出しには負荷がかかります。通常速度は同条件で計測を無効にして比較してください。

- kernel_ms、gpu_memcpy_ms、gpu_memset_ms はそれぞれ全ストリームの区間の和集合です。h2d_ms と d2h_ms は転送方向別の内訳です。top_kernel_sum_ms は個別カーネルの延べ時間です。
- busy_ms はカーネル・転送・メモリ初期化の重なりを除いた時間です。gap_ms は測定区間内にこのプロセスのGPU処理が観測されなかった時間です。他プロセスの利用や空白の原因までは判定できません。
- host_sync_ms は観測されたCUDA同期APIの経過時間、worker_join_ms は親が逆伝播タスクの完了を待ちストリーム間依存を設定する時間、rollout_ms は対局・結果収集を含む親の経過時間です。これらはGPUの処理時間と重なることがあります。
- GPUカーネルを記録できない場合はエラーにします。更新数がウォームアップ以下の場合は局数を増やすか WB_CUDA_WARMUP を小さくしてください。

### 混合対戦のワーカー計測

`WB_WORKER_PROFILE=profiles` を設定して train_pool.py を実行すると、
通常終了時に各CPUワーカーの対局処理を profiles/worker-PID.prof に保存します。
`python -m pstats profiles/worker-123.prof` で開き、`sort cumulative`、
`stats 30` で内訳を確認します。C++呼び出しはPython側の呼び出し元に含まれます。
計測負荷があるため速度比較時は環境変数を解除してください。

### 学習速度の比較

C++の強制手処理を使用するには `python build_native.py` で再ビルドします。
混合対戦では各モデルのCPU推論領域を候補数に応じて256行から最大8192行まで
拡張します。それを超える場合は通常のPyTorch処理を使います。ジョブ数は変えません。

CUDAでは `WB_COPY_STREAM=0` で転送専用ストリームを、
`WB_FLAT_LOSS=0` で平坦な方策の解析的な損失勾配を個別に無効化できます。
既定値はいずれも1です。各設定はプロセス起動前に指定します。
速度比較では `WB_CUDA_PROFILE=0` にし、モデル、seed、局数、バッチサイズ、
ワーカー数を固定して保存先だけを毎回変更してください。
転送とカーネルの重複は `WB_CUDA_WARMUP=4 WB_CUDA_PROFILE=8` で別途確認します。

### C++ワーカーの計測と切り替え

ネイティブライブラリを再ビルドすると、混合対戦で `WB_WORKER_PROFILE` の
出力先に native-PID.csv も生成します。単位はナノ秒です。step は apply と
legal を含み、legal には初期局面も含まれます。features は別計測です。
`WB_DIRECT_ROWS=0` で特徴量の直接書き込みを無効にできます。
`WB_CPU_SAMPLE=native` はCPU float32用のC++抽選を有効にします。
既定の compatible と同じ個数の乱数を使いますが、丸めで選択が変わる場合があります。

混合対戦で `WB_PACK_WEIGHTS=1` にするとCPU推論用の第1層重みを連続配置し、
学習側をジョブごとに更新します。`WB_ACTIVE_GAMES=16` では各ジョブで同時に進める
対局を16局に制限し、空きに未開始の対局を補充します。乱数の消費順が変わります。
両方とも既定は0（従来の重み配置、同時対局数の制限なし）です。

### CUDA転送量と学習データ準備

- `WB_PREFETCH=1` はCUDAの並列逆伝播で平坦な学習データを別スレッドで
  最大2チャンク先読みします。階層型と素材計算共有では従来の経路を使います。
- `WB_SPARSE_TRANSFER=1` は特徴量を非ゼロ値と位置に圧縮してから転送し、
  GPU上で復元します。密な入力では圧縮せず、サイズ・行動・報酬もそのまま送ります。
  C++の再ビルドでネイティブ圧縮を利用できます。圧縮時間と復元時の追加メモリが
  必要なので、両設定は既定で無効です。個別に速度とピークメモリを比較してください。
