# 入力とモデル

入力の生成は `wb/features/encoder.py`、履歴は `history.py`、H2 のワーカー実装は
`wb/features/h2/` にあります。モデルは `wb/models/policy.py` と `value.py`、
チェックポイント処理は `checkpoint.py` にあります。

`wb/features/schema_f7eba14.json` は移行前の5ファイルと分割後のファイルの対応表です。
検証した分割後ファイルのハッシュが一致するときだけ旧識別子を使用します。
構成ファイルの編集やカードデータの変更はスキーマに反映されます。
通常の変更時にはこの対応表を更新しないでください。

## 最初に読む部分

Python標準ライブラリだけで必要箇所を行番号付きで表示できます。表示内容は抜粋です。編集は表示された元ファイルに行います。

|コマンド|対象|
|---|---|
|python focus.py model|方策、Embedding、価値ネットワーク|
|python focus.py input|特徴量生成と候補手|
|python focus.py loss|バッチ損失、逆伝播、クリップ|
|python focus.py pool|混合学習の割り当て、収集|
|python focus.py cpu|CPU推論と第1層分割|

python focus.py model --export wb_model.py でPyTorchのみで動くモデル定義を新規出力します。単体版の変更は本体へ自動反映されません。語彙サイズは配布時625（padding込み）。カード集合や入力構造を変更したら再出力し、python -m unittest tests.models.test_model で確認してください。
