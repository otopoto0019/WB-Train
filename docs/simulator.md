# シミュレーター

## 単体シミュレーター（C++17）

`native` だけでビルドできます。Python、PyTorch、Cython、pool.zip は不要です。
カード定義と各効果は実行ファイルに組み込みます。Windows x64 で Zig 0.13 が PATH にある場合は、リポジトリ直下で次を実行します。

```powershell
./native/scripts/build.ps1
0, 0 | ./build/wb_sim.exe 5 data/decks/p1.json data/decks/p2.json
```

CMake と C++17 コンパイラを使う場合は次の手順です。

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/wb_sim 5 data/decks/p1.json data/decks/p2.json
```

引数は乱数シード（符号なし64ビット）、先攻デッキ、後攻デッキです。デッキは同梱 JSON と同じ形式で、cards に40枚のIDを指定します。単体版はカードIDからクラスを判定します。
起動直後と各操作後に、手番、公開情報、合法手、報酬、終局フラグ、勝者を含む UTF-8 JSON を1行出力します。
標準入力には直前の actions の添字を0始まりで渡します。上の例は両者が初手をすべてキープします。done が true になったら入力を終了します。

共有ライブラリの C API は [api.h](../native/simulator/include/api.h) にあります。wb_create で対局を作り、wb_advance に初期状態では -1、以降は合法手の添字を渡します。手番、合法手数、勝者が固定長の WBFrame に入ります。最後に wb_free で破棄します。旧 wb_state と wb_step は廃止したため、共有ライブラリを再ビルドしてください。

wb_features は呼び出し元の連続 float32 配列に局面 1140 要素と合法手数 × 148 要素を書き込みます。容量は要素数で指定します。ログと旧モデルの公開状態は wb_snapshot が返すバイナリを次の取得または破棄までに読み取ってください。JSON 出力は単体 CLI の表示専用です。
各対局の乱数と状態は独立しています。同じハンドルへの呼び出しは直列化してください。失敗時は wb_error を確認してください。

- [simulator.hpp](../native/simulator/core/simulator.hpp) が初手交換、手番、観測と報酬を管理します。対局ルールは [battle.inc](../native/simulator/rules/battle.inc) と [rules.inc](../native/simulator/rules/rules.inc) が取り込む各ファイルにあります。
- [cards.inc](../native/simulator/data/cards.inc) と [constants.inc](../native/simulator/data/constants.inc) は同梱カードプールの固定データです。カード追加時はこれら、[vocab.inc](../native/simulator/data/vocab.inc) の語彙・対象分類と C++ の効果処理を更新し、再ビルドしてください。Python 版の変更は自動反映されません。

## 学習との接続

PyTorch 学習環境では次のコマンドで単体版と H2 特徴量拡張をまとめてビルドできます。Windows では Zig を requirements-native.txt から導入します。Linux では CMake と C++17 コンパイラが必要です。再ビルド時は学習プロセスを停止してください。

```powershell
python -m pip install -r requirements-native.txt
python build_native.py
$env:WB_SIMULATOR = 'cpp'
python -m unittest -v
```

- train_pool.py、train_cpu_rollout.py、GPU学習とCPU並列学習は共有ライブラリを自動検出します。WB_SIMULATOR=cpp は未ビルド時にエラーとし、python は参照実装、auto は自動選択です。
- Python 側の [native_env.py](../wb/environment/native_env.py) は ctypes で C API を呼び出します。学習、特徴量の PyTorch 接続、対局ログの整形には引き続き Python を使います。wb.environment.python_env.ShadowverseEnv、単局CPU学習、入力監査、リーサル探索には従来の Python 版を残しています。
- 幅1288の Embedding 付き H2 ワーカーはログなしの場合、中央推論とワーカー推論の両方で C++ シミュレーターから NumPy に直接書き込み、PyTorch とメモリを共有します。合法手が1つなら生成を省きます。WB_FEATURES=python で従来版に固定できます。Python シミュレーターで WB_FEATURES=cpp を指定した場合は _wb_features 拡張が必要です。
- python build_native.py --features-only で特徴量だけをビルドできます。--clean は現在の Python 用の拡張と単体版の成果物を取り除きます。通常ビルドでは旧 Cython 拡張も取り除きます。
- test_simulator は Python 版と全手の状態を比較します。WB_PARITY_GAMES で公開状態、WB_H2_GAMES で特徴量の比較局数を指定できます。未ビルド時には対象のテストがスキップされます。
