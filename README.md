# WB Train · Rev17 学習単独版

混合自己対戦の入口は [train.py](train.py) です。既存の `train_pool.py`、
`train_policy.py`、`train_cpu_rollout.py`、`compare.py`、`focus.py` も使えます。

## セットアップ

プロジェクト直下で実行します。CUDA 学習には対象 GPU に対応した PyTorch が必要です。
旧構成でビルドした拡張は旧モジュールを参照するため、更新後に再ビルドしてください。

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-native.txt
python build_native.py
python -m unittest discover -s tests
```

Windows x64 では Zig、Linux では CMake と C++17 コンパイラを使います。
Python 版だけを使う場合はネイティブ依存関係とビルドを省略できます。

## 学習

CPU で試す場合は次のコマンドを使います。

```powershell
python train.py --config configs/train.yaml --device cpu --workers 2 --games 16 --batch-size 8
```

GPU で 128 局ずつ学習するプリセットです。

```powershell
python train.py --config configs/train.yaml
```

`train.py` は実行ごとに `runs/` にディレクトリを作ります。保存した設定は
`config.yaml`、実行情報は `metadata.json`、最終重みは `checkpoints/final.pt`、
計測結果は `profiles/` に入ります。`--output` と `--runs-dir` で保存先を指定できます。
従来のコマンドでは保存方法と既定の学習パラメーターを維持しています。

## 目的別の案内

| 目的 | 参照先 |
|---|---|
| ファイルの配置と移行時の注意 | [構成ガイド](docs/architecture.md) |
| 設定、再学習、対戦評価 | [学習と評価](docs/training.md) |
| ゲームルール、C++ ビルドと API | [シミュレーター](docs/simulator.md) |
| ニューラルネット、特徴量、入力互換性 | [入力とモデル](docs/features.md) |
| CPU・GPU 計測、推論と並列化 | [実行方式と計測](docs/performance.md) |
