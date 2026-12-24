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
