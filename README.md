# WB Train · Rev17 学習単独版

混合自己対戦の入口は [train.py](train.py) です。既存の `train_pool.py`、
`train_policy.py`、`train_cpu_rollout.py`、`compare.py`、`focus.py` も使えます。

## 第11弾のローテーション

[Deck Portal のカード一覧](https://shadowverse-wb.com/ja/deck/cardslist/?battle_format=1) に基づき、第11弾「トゥインクル・スノーフェスタ」全78枚を追加し、第5弾「花酔遊戯」全76枚を除外しました。デッキに採用できるのはベーシック、第6〜11弾と「ストームブラスト」の計518枚です。「暗闘のニンジャマスター」は個別データの `is_include_rotation` が false のため、「密やかな侵入」で場に出すカードとして扱います。

Python版は `data/cards/pool.zip`、単体C++版は `native/simulator` の組み込み定義を参照します。以前のビルドを使っている場合は再ビルドしてください。`python -m unittest tests.game.test_snow_festa tests.game.test_simulator` でデッキ検証、代表的なカード効果、両実装の対戦結果を確認できます。

`data/cards/vocabulary.json` はカードIDを学習用の番号順に並べたものです。第10弾時点から継続するカードの番号と、H2の履歴625列を維持しています。625番以降にはプレイされないクレストと信仰の効果だけを割り当てています。同梱の旧モデルを `compare.py` や `train_policy.py --load` で読み込むと、新しいカードの埋め込みと対応する履歴列の重みをゼロで初期化します。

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

### 第2段階のカード表現とリーサル蒸留

教師データを作り、同梱モデルを起点に CPU で短く試す例です。教師の出力には新しいファイル名を指定します。

```powershell
python tools/collect_lethal.py --games 16 --output runs/lethal.pt
python train.py --config configs/train.yaml --config configs/phase2.yaml --device cpu --workers 2 --games 32 --batch-size 8 --load checkpoints/opponents/policy1000000_I_G_3l.pt --lethal-data runs/lethal.pt
```

`configs/phase2.yaml` は手札・盤面の共有エンコーダーを有効にします。教師を省略するとカード表現だけを試せます。
[各条件の比較と再開方法](docs/training.md#カード表現とリーサル蒸留) と [入力の構成](docs/features.md#カードエンコーダー) を参照してください。

### 第3段階の対戦相手選択・学習方式・異種デッキ評価

`configs/phase3.yaml` は苦手な固定相手を多めに選ぶ PFSP、GAE、ターン別の価値予測誤差を有効にします。第2段階の設定は任意です。

```powershell
python train.py --config configs/train.yaml --config configs/phase3.yaml --device cpu --workers 2 --games 32 --batch-size 8
python compare.py checkpoints/opponents/policy1000000_I_G_3l.pt checkpoints/opponents/policy1000000_I_G_3l_repo2.pt --deck data/decks/p1.json --other-deck data/decks/p2.json --pairs 5 --seed 12000000 --value-metrics --measure-lethal --report runs/matchups.json
```

同じ学習コマンドに `--algorithm ppo` を加えると、収集した対局を複数回使う実験になります。[PFSP・GAE・PPOの比較方法](docs/training.md#対戦相手と学習方式の比較) を参照してください。

### 第4〜7段階の探索・モデル拡張・自己対戦

| 段階 | 使い方 |
|---|---|
| 4　自ターン探索 | `compare.py` に `--beam after` を追加。価値重みが必要 |
| 5　融合枚数の学習 | `train.py` に `--config configs/phase5.yaml` を追加 |
| 6　カードと候補手のAttention | `train.py` に `--config configs/phase6.yaml` を追加 |
| 7　探索蒸留・世代更新 | `tools/collect_search.py` と `train.py --search-data`、または `tools/selfplay_search.py` |

既存モデルでの比較、CPUでの試行、世代更新の手順は[学習ガイド](docs/training.md)にあります。

### 融合方式の比較・リーサル計測・再開

```powershell
python tools/compare_fusion.py --device cpu --workers 2 --games 128 --batch-size 8 --pairs 20
```

通常方式と階層型を個別に学習し、対戦結果とリーサル見逃し率を `runs/fusion_*/summary.json` にまとめます。
既存モデルは `compare.py --measure-lethal` で評価でき、`train.py --resume` で途中保存した学習を再開できます。
[コマンド例と集計方法](docs/training.md#融合の学習方式を比較する) を参照してください。

## 目的別の案内

| 目的 | 参照先 |
|---|---|
| ファイルの配置と移行時の注意 | [構成ガイド](docs/architecture.md) |
| 設定、再学習、対戦評価 | [学習と評価](docs/training.md) |
| ゲームルール、C++ ビルドと API | [シミュレーター](docs/simulator.md) |
| ニューラルネット、特徴量、入力互換性 | [入力とモデル](docs/features.md) |
| CPU・GPU 計測、推論と並列化 | [実行方式と計測](docs/performance.md) |
