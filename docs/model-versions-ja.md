# GitHub Pages のモデル更新

[モデルの更新履歴](https://stdll00.github.io/Stsbot/#versions)では、ブラウザで動作するモデルとPCでの検証結果を分けている。公開中の重み、表示する版、日付、計測結果は [web/versions.json](../web/versions.json) で管理する。

## 自動公開

`master` に push すると [Stsbot Pages](https://github.com/stdll00/Stsbot/actions/workflows/pages.yml) が4キャラのモデルとサイトを生成する。モデルのハッシュ、掲載した比較結果、ブラウザ用の推論、WebAssembly の通し再生を検証してから、GitHub Pages に配信する。ビルドや検証に失敗したときは直前の公開版が残る。

配信後はトップページとモデル一覧のコミットが一致することを自動確認する。更新履歴の末尾から公開中のソースに移動できる。同じコミットを再公開するときは Actions の「Stsbot Pages」から `master` を指定して手動実行できる。Pages の配信元は GitHub Actions で、配信用ブランチへの追加の push は不要。

## 公開中のモデルを更新する

1. [scripts/model_versions.py](../scripts/model_versions.py) の `MODELS` で公開版、`PREVIOUS` で比較用の旧版を指定する。アイアンクラッドは grouped を ONNX に書き出し、残りの3キャラは keyed と paired を配布する。ブラウザは選択したキャラの npz のみを必要に応じて読み込み、SHA-256 を検証する。
2. 更新するキャラの旧版を JSON の `previous` へ移し、`models` に版、公開日、ファイル名の拡張子を除いた `family`、元の npz の SHA-256 を記入する。Windows では `Get-FileHash -Algorithm SHA256` で求められる。英字は小文字で記入する。`example` は新モデルが終盤まで進んだことをブラウザで確認した表示用シード。
3. `history` の先頭に公開日・キャラ・版を合わせた `live` の項目を追加する。複数キャラは `hero` に配列で記載し、全員に共通する変更だけを `all` とする。旧版は `past` に移す。一部だけを更新したら、旧版の項目を対象キャラごとに分割する。戦績画面では最新の `live` の成績を比較する。グラフには同じ単位の指標を使う。
4. `python -m scripts.model_versions` と `python -m pytest -q tests/test_model_versions.py` で一致を確かめる。更新した重みと設定、比較結果をまとめて `master` へ push し、配信後に `#versions` とランデモを開いて確認する。

ブラウザの集計単位はキャラ・版・シード。最初の4キャラ公開時の記録には版がないので、同じ重みの v1.0 として読み取る。既存の保存キーはそのまま残す。[新旧比較](https://stdll00.github.io/Stsbot/#compare)では旧版・公開版の順に実行し、再生時に手動で介入した後もそれぞれの版を使う。比較ランは通常の戦績に含めない。

[v1.2 の比較記録](../experiments/browser-v1.2/README.md)では公開構成に合わせ、PC 側で paired は `--no-assist`、keyed は `--strategy keys` を使う。配信用のファイルを生成後、`python -m scripts.check_students` で新旧両版の推論を PyTorch と照合する。配信後に `#compare` の「終盤の例を入力」から分岐点と鍵判断を開けることも確認する。

## PC での検証結果だけを追加する

`models` は変えず、`history` に `research` の項目を追加する。画面・データ更新だけで学習済みモデルの版を上げない。検証中の版は公開版と区別して管理する。掲載時は評価対象、比較する戦術、標本数、単位を明記する。同一のシード群を使った比較は合算しない。途中局面からの勝率とネオー開始の通し勝率は別々に扱う。
