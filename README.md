# WB Train · Rev17 学習単独版

Rev17の学習側はRev14一式から変更がないため、その学習実装を使用。Advisor、画像認識、過去の検証素材は不要です。engine/ はカード効果です。既存の入力スキーマ算出に使う5ファイルは維持しています。

## 最初に読む部分

Python標準ライブラリだけで必要箇所を行番号付きで表示できます。表示内容は抜粋です。編集は表示された元ファイルに行います。

|コマンド|対象|
|---|---|
|python focus.py model|方策、Embedding、価値ネットワーク|
|python focus.py input|特徴量生成と候補手|
|python focus.py loss|バッチ損失、逆伝播、クリップ|
|python focus.py pool|混合学習の割り当て、収集|
|python focus.py cpu|CPU推論と第1層分割|

python focus.py model --export wb_model.py でPyTorchのみで動くモデル定義を新規出力します。単体版の変更は本体へ自動反映されません。語彙サイズは配布時625（padding込み）。カード集合や入力構造を変更したら再出力し、python -m unittest test_model で確認してください。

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

## シミュレーターと H2 特徴量の C++ 拡張

学習環境で次を実行します。Windows x64 は Zig、Linux は C++17 コンパイラを使います。

```powershell
python -m pip install -r requirements-native.txt
python build_native.py
python -m unittest -v
```

build_native.py は battle、rl_api、catalog、mechanics、amulets、card_modes と engine 配下の全効果モジュールを Cython で C++ に変換し、同名の CPython 拡張として配置します。攻撃・進化候補の列挙と戦闘ダメージ解決には native/combat.cpp を使います。状態は Python オブジェクトで保持し、実行には CPython が必要です。

- 学習プロセスを停止してからビルドしてください。ビルド後は拡張が .py より優先されるので、ルール変更後や更新を取得した後は再ビルドしてください。
- 特徴量だけビルドする場合は python build_native.py --features-only を使います。すでに配置したシミュレーター拡張は残ります。
- 現在の Python 用の拡張を削除してソース版に戻すには python build_native.py --clean を実行します。
- test_simulator は拡張の読み込みと、別プロセスで実行した Python 版との対局履歴の一致を検証します。未ビルド時は拡張専用テストをスキップします。

幅1288、Embeddingあり、ログなしの WorkerEnv では拡張を自動選択します。
WB_FEATURES=cpp で未ビルドをエラーに、python で従来版に固定できます。
カードコストと対象領域の解決には既存ルールを共有します。ログ用スナップショットや旧入力形式は従来版を使います。

## 推論の中央集約

train_pool.py は親プロセスの --device 上で学習モデルと固定相手ごとに全ワーカーの局面をまとめて採点します。
train_cpu_rollout.py は親の CPU で推論し CUDA で更新します。抽選は親の CPU で行い、固定相手の選択は学習から除外します。
従来の各ワーカー推論に戻す場合は WB_INFERENCE=worker を指定してください。--rollout-jobs は従来方式のみで有効です。
抽選順が変わるため、同じ seed でも従来方式と対局結果が変わる場合があります。
