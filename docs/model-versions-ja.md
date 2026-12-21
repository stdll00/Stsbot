# GitHub Pages のモデル更新

[モデルの更新履歴](https://stdll00.github.io/Stsbot/#versions)では、ブラウザで動作するモデルとPCでの検証結果を分けている。公開中の重み、表示する版、日付、計測結果は [web/versions.json](../web/versions.json) で管理する。

## 自動公開

`master` に push すると [Stsbot Pages](https://github.com/stdll00/Stsbot/actions/workflows/pages.yml) が4キャラのモデルとサイトを生成する。モデルのハッシュ、掲載した比較結果、ブラウザ用の推論、WebAssembly の通し再生を検証してから、GitHub Pages に配信する。ビルドや検証に失敗したときは直前の公開版が残る。

配信後はトップページとモデル一覧のコミットが一致することを自動確認する。更新履歴の末尾から公開中のソースに移動できる。同じコミットを再公開するときは Actions の「Stsbot Pages」から `master` を指定して手動実行できる。`github-pages` 環境は `master` からの配信を許可している。設定画面には従来の `gh-pages` が残っているが、こちらへの追加の push は不要。古い配信ファイルを push すると旧版に戻る可能性がある。

## 公開中のモデルを更新する

1. [scripts/model_versions.py](../scripts/model_versions.py) の `MODELS` で公開版、`PREVIOUS` で比較用の旧版を指定する。アイアンクラッドは grouped を ONNX に書き出す。サイレントの v1.3〜v1.5 は共通の city-route を使う。v1.4 以降は終盤用の late.npz、v1.5 は第3幕用の act3.npz も読み込む。ディフェクトとウォッチャーは keyed と paired を配布する。ブラウザは選択したキャラの npz のみを必要に応じて読み込み、SHA-256 を検証する。
2. 更新するキャラの旧版を JSON の `previous` へ移し、`models` に版、公開日、ファイル名の拡張子を除いた `family`、元の npz の SHA-256 を記入する。Windows では `Get-FileHash -Algorithm SHA256` で求められる。英字は小文字で記入する。`example` は新モデルが終盤まで進んだことをブラウザで確認した表示用シード。
3. `history` の先頭に公開日・キャラ・版を合わせた `live` の項目を追加する。複数キャラは `hero` に配列で記載し、全員に共通する変更だけを `all` とする。一部だけを更新したら旧版の `retired` 配列に更新したキャラを加える。全員の更新が済んだら `retired` を外し、旧版の状態を `past` にする。戦績画面では最新の `live` の成績を比較する。グラフには同じ単位の指標を使う。
4. `python -m scripts.model_versions` と `python -m pytest -q tests/test_model_versions.py` で一致を確かめる。更新した重みと設定、比較結果をまとめて `master` へ push し、配信後に `#versions` とランデモを開いて確認する。

ブラウザの集計単位はキャラ・版・シード。最初の4キャラ公開時の記録には版がないので、同じ重みの v1.0 として読み取る。既存の保存キーはそのまま残す。[新旧比較](https://stdll00.github.io/Stsbot/#compare)では旧版・公開版の順に実行し、再生時に手動で介入した後もそれぞれの版を使う。比較ランは通常の戦績に含めない。

[v1.2 の比較記録](../experiments/browser-v1.2/README.md)では公開構成に合わせ、PC 側で paired は `--no-assist`、keyed は `--strategy keys` を使う。配信用のファイルを生成後、`python -m scripts.check_students` で新旧両版の推論を PyTorch と照合する。配信後に `#compare` の「終盤の例を入力」から分岐点と鍵判断を開けることも確認する。

[v1.3 の比較記録](../experiments/browser-v1.3/README.md)では新旧とも `--strategy keys` を使用した。PC はガイドが選んだ手に候補を絞り、ブラウザは手動介入できるよう元の候補と評価値を残す。鍵の取得補助が働くときは、鍵を逃さない候補の中から再度選ぶ。

[v1.4 の比較記録](../experiments/browser-v1.4/README.md)では、連戦の開始時に先読みを使うか決め、心臓戦では専用の重みを使う。公開する構成は `models.silent.search` の SHA-256、山札の数、ターン数、しきい値で特定する。手動介入後も同じ連戦では最初の判断を引き継ぐ。

自動公開では `python -m scripts.check_late` が50階に届いた全件の記録を再生する。さらに `python -m scripts.check_students` がブラウザ用の先読み処理で選んだ手と、PC で試した仮の戦闘の入力・出力を確認する。続く `node scripts/check_pages.mjs` が同じ分岐を WebAssembly で再現し、観測・イベント・終了状態の一致と元の局面が変化していないことを検証する。

[v1.5 の比較記録](../experiments/browser-v1.5/README.md)では、同じ4万シードのうち34階に届いた全件を `python -m scripts.check_act3` で再生する。先読み後の最終手が鍵を放棄しないことも検査する。エリート戦の途中で手動介入した場合、戦闘開始時の判定を同じ階の間だけ引き継ぐ。

比較用の `previous.silent` は v1.4、`archive.silent` は v1.3。「第3幕の例を入力」で v1.4、「心臓撃破例を入力」で v1.3 を選び直す。旧版の重みは1ファイルで共用するため、版ごとの重みが異なるときは比較用ファイルの出力と読み込みも変更する。

## PC での検証結果だけを追加する

`models` は変えず、`history` に `research` の項目を追加する。画面・データ更新だけで学習済みモデルの版を上げない。検証中の版は公開版と区別して管理する。掲載時は評価対象、比較する戦術、標本数、単位を明記する。同一のシード群を使った比較は合算しない。途中局面からの勝率とネオー開始の通し勝率は別々に扱う。
