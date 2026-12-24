# 構成ガイド

## 変更箇所の探し方

| 作業 | 主なファイル |
|---|---|
| 学習条件を変える | `configs/train.yaml`、`wb/training/config.py` |
| 学習コマンドの引数や処理の振り分けを変える | `wb/training/cli.py`、`pool.py` |
| モデルを変更する | `wb/models/policy.py`、`value.py`、`factory.py` |
| 重みの保存と読み込みを変更する | `wb/models/checkpoint.py` |
| 損失や勾配を変更する | `wb/training/loss.py`、`batch.py`、`gradient.py` |
| 学習ループと並行実行を変更する | `wb/training/trainer.py`、`pipeline.py`、`cuda/` |
| 固定相手の割り当てを変更する | `wb/rollout/scheduler.py`、`opponent_pool.py` |
| CPU 推論を変更する | `wb/rollout/inference/`、`native/inference/` |
| 履歴やワーカー間通信を変更する | `wb/rollout/replay.py`、`shared_memory.py` |
| 入力形式を変更する | `wb/features/`、`native/features/` |
| カードの効果を変更する | `wb/game/effects/`、`native/simulator/effects/` |
| 環境の reset・step を変更する | `wb/environment/python_env.py`、`native_env.py` |
| 勝率比較・リーサル探索 | `wb/evaluation/` |
| 計測・ログ・入力監査 | `wb/monitoring/` |
| ファイルの保存先・互換パス | `wb/paths.py` |

## データの流れ

1. 学習入口で設定を読み、モデルとオプティマイザを作成します。
2. 混合対戦では `rollout` が対戦相手と席を決め、各ワーカーが環境を進めます。
3. 特徴量から方策を採点し、学習側の選択履歴を共有メモリ経由で回収します。
4. `training` が終局報酬を使って勾配を累積し、バッチ単位で更新します。
5. `models/checkpoint.py` が保存した重みを評価と追加学習で読み込みます。

## 旧配置からの移行

- デッキは `data/decks/`、カードデータは `data/cards/pool.zip` にあります。
- 同梱の固定相手は `checkpoints/opponents/` です。`pretrained/` と `trained/`
  は手元で管理する重み用です。従来の `pt/` も出力先として使えます。
- 同名の手元ファイルを優先し、見つからないときは旧デッキ名と同梱相手の
  `pt/...` を新しい配置に解決します。
- Python の内部モジュールを直接 import する外部スクリプトは新しいパスに変更します。
  例として `from rl_api import ShadowverseEnv` は
  `from wb.environment.python_env import ShadowverseEnv` に変更します。
- テストは `tests/` の各機能別ディレクトリから実行します。
  全体は `python -m unittest discover -s tests`、ゲーム単体は
  `python -m unittest discover -s tests/game` です。
