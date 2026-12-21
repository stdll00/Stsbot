# GitHub Pages のモデル更新

[モデルの更新履歴](https://stdll00.github.io/Stsbot/#versions)では、ブラウザで動作するモデルとPCでの検証結果を分けている。公開中の重み、表示する版、日付、計測結果は [web/versions.json](../web/versions.json) で管理する。

## 公開中のモデルを更新する

1. [scripts/model_versions.py](../scripts/model_versions.py) の `MODELS` で使用するファイルを指定する。アイアンクラッドは grouped を ONNX に書き出し、残りの3キャラはそれぞれの paired を配布する。ブラウザでは学習時と同じ TacticalFeatures を使い、受信した npz の SHA-256 を検証する。
2. 別の重みに更新したキャラに新しい版を割り当てる。例は `v1.1`。JSON の `models` で版、公開日、ファイル名の拡張子を除いた `family`、元の npz の SHA-256 を更新する。Windows では `Get-FileHash -Algorithm SHA256` で求められる。英字は小文字で記入する。
3. `history` の先頭に公開日・キャラ・版を合わせた `live` の項目を追加する。複数キャラは `hero` に配列で記載し、全員に共通する変更だけを `all` とする。旧版は `past` に移す。一部だけを更新したら、旧版の項目を対象キャラごとに分割する。戦績画面では最新の `live` の成績を比較する。グラフには同じ単位の指標を使う。
4. `python -m scripts.model_versions` と `python -m pytest -q tests/test_model_versions.py` で一致を確かめる。サイト生成時にも同じ検証が動く。`scripts.build_pages` で再生成し、`python -m scripts.check_advisor` と `node scripts/check_pages.mjs` を実行する。配信先は `gh-pages` ブランチのルート。配信後に `#versions` とランデモを開いて確認する。

ブラウザの集計単位はキャラ・版・シード。最初の4キャラ公開時の記録には版がないので、同じ重みの v1.0 として読み取る。既存の保存キーはそのまま残す。[v1.1 の比較記録](../experiments/browser-v1.1/README.md)と配信モデルの数値照合には `python -m scripts.check_students` も使う。

## PC での検証結果だけを追加する

`models` は変えず、`history` に `research` の項目を追加する。画面・データ更新だけで学習済みモデルの版を上げない。検証中の版は公開版と区別して管理する。掲載時は評価対象、比較する戦術、標本数、単位を明記する。同一のシード群を使った比較は合算しない。途中局面からの勝率とネオー開始の通し勝率は別々に扱う。
