# GitHub Pages のモデル更新

[モデルの更新履歴](https://stdll00.github.io/Stsbot/#versions)では、ブラウザで動作するモデルとPCでの検証結果を分けている。公開中の重み、表示する版、日付、計測結果は [web/versions.json](../web/versions.json) で管理する。

サイレントの v1.17 は PC 版の `planner-assist` と同じ判断を使う。49階まではカード削除で呪いを優先し、痛み・凡庸・後悔を持っていて削除できる店では先に削除する。イベントでは「大きな魚」「黄金の社」「霊廟」で呪いを避ける。16〜49階はカードの組み合わせを評価し、50・51・55・56階の戦闘では山札4通りで2ターン先を読む。[3階で痛みを削除する例](https://stdll00.github.io/Stsbot/#compare/4DR6FMESZAQTG)では、v1.7 は20階、v1.17 は33階まで到達した。これは1シードの比較で、歴代グラフの2万件には v1.17 を含めていない。過去の検証版は当時の重みと設定を使う。

[心臓撃破の4例](https://stdll00.github.io/Stsbot/#wins)から各キャラの比較を開ける。「撃破の手」で最終手に移動できる。標準のランダム対戦はサイレントが v1.17、他の3キャラが v1.7。比較画面の候補にある v1.8 はサイレント、ディフェクト、ウォッチャーの終盤の先読みを増やした検証版。更新履歴の「v1.8」では、新しく抽選したディフェクトとウォッチャーの各4,096件を表示する。[勝った例と負けた例、夜間の記録と再現手順](../experiments/browser-v1.8/README.md)を公開している。

[v1.9 のボス連戦](https://stdll00.github.io/Stsbot/#double)では、新しく抽選した3組について、各組と合計の両方を確認できる。ディフェクトとウォッチャーで v1.7 → v1.9 を選ぶと、50・51階で専用の評価モデルを使う。v1.9 → v1.9.1 では、さらに55階から v1.8 と同じ先読みを使う。[残りHP20で勝ったウォッチャー](https://stdll00.github.io/Stsbot/#compare/38ND5HHA98ZCN)と[心臓に届かなくなった例](https://stdll00.github.io/Stsbot/#compare/3WCSY3F8K99HT)で、最初に選択が分かれた手を見比べられる。[実験の記録](../experiments/double-boss/README.md)では、この追加検証と、設定を固定した後の別の2,048シードを分けている。

[v1.10 の比較](https://stdll00.github.io/Stsbot/#v1.10)では、サイレントとディフェクトの33階、ウォッチャーの心臓戦に限って先読みを増やした。新たに抽選した2組で、両キャラの第3幕進出は増加。ウォッチャーは4,096シードから心臓戦に23回届いたが、両版とも撃破0回だった。過去の58戦では[HP24で新しく勝った戦い](https://stdll00.github.io/Stsbot/#compare/2YL0A47Z3PT8S)と[以前の勝ちを失った戦い](https://stdll00.github.io/Stsbot/#compare/38ND5HHA98ZCN-v1.10)が1件ずつある。[抽選と検証の記録](../experiments/search-v1.10/README.md)で、設定を選んだデータと新規評価を区別している。

グラフの最初のプルダウンでキャラ別の新旧比較を選べる。サイレントの歴代グラフでは、v1.0〜v1.7 を同じ2万シードで比較できる。プルダウンで到達地点を選び、各版の行を押すと、直前の版から新たに達成した件数と達成できなくなった件数が分かる。下の更新履歴には各公開時の評価を残しているため、シード群や件数はグラフと異なる場合がある。

[v1.11 のデッキ構築とHP温存](https://stdll00.github.io/Stsbot/#v1.11)では、ウォッチャーが第4幕の休憩所と店で、矛と盾に備えてカードの強化・購入・見送りやポーションを選ぶ。v1.10 との比較で、新規8,192シードのうち第4幕に進んだ75件の平均HPは32.2から34.3に増えた。心臓に届かなかった場合は0で集計。心臓撃破は各1件で、[回し蹴りを見送って勝った例](https://stdll00.github.io/Stsbot/#compare/3FHXDQZ4DMFGG)と[HPを残しても負けた例](https://stdll00.github.io/Stsbot/#compare/4M6LR09E87YWF)がある。検証版として比較画面で選べる。[変更ごとの成績・過去120件・再現手順](../experiments/supplies-v1.11/README.md)も参照。

[v1.12 のデッキ比較](https://stdll00.github.io/Stsbot/#v1.12)では、ウォッチャーの休憩所と店の先読みを残し、矛と盾での戦い方を v1.10 に戻した。別の8,192シードで第4幕に到達した101件を3版で比較。心臓到達は v1.10 が63件、v1.11 が58件、v1.12 が60件で、撃破は各2件だった。[準備と戦闘を分けた検証結果](../experiments/deck-v1.12/README.md)で、強化や削除がHPにどう影響したかを確認できる。

[v1.13 のボス連戦](https://stdll00.github.io/Stsbot/#v1.13)では、50・51階の判断に使うモデルを追加学習した。評価にはさらに別の8,192シードを使用。50階に到達した922件のうち、v1.12 に比べて矛と盾に進んだのは83件から102件、心臓到達は61件から72件に増えた。撃破は各3件。[新たに勝てた例](https://stdll00.github.io/Stsbot/#compare/4TPZZT4NEXCK9)と[勝ちを逃した例](https://stdll00.github.io/Stsbot/#compare/4KNDVAKX3LBFN)で、最初に手が分かれた場面と残りHPを比較できる。[学習と抽選別の結果](../experiments/boss-v1.13/README.md)も参照。両版ともウォッチャーの検証版で、標準は v1.7 のまま。

[v1.14 のデッキパワー](https://stdll00.github.io/Stsbot/#v1.14)では、ウォッチャーのスタンス循環とサイレントの残像・手札交換をカード選択と心臓戦の先読みに使う。保存したデッキで再計算した心臓戦はスライダーで1周ずつ、または1手ずつ確認できる。開始HP別の過去の成績と、各キャラの新規2,048シードを分けて掲載した。[残像を2枚にした分岐](https://stdll00.github.io/Stsbot/#compare/2ZDSSA54PJ2UN)では両版とも33階で敗れている。比較画面で選べる検証版。[評価方法と再現手順](../experiments/power-v1.14/README.md)も参照。

[v1.15 のウォッチャー](https://stdll00.github.io/Stsbot/#v1.15)では、噴火の強化で往復できる場合などに猪突猛進や安いスタンス変更を早めに取る。新規4,096件で第3幕入口の循環候補は8件から40件、心臓到達は29件から27件、撃破は各1件。50階の候補10件はすべて猪突猛進を発動したが、同じ手順で2周できた例はなかった。[33階から50階へ進んだ例](https://stdll00.github.io/Stsbot/#compare/4N7NWQUJU4GQ6)と[心臓に届かなくなった例](https://stdll00.github.io/Stsbot/#compare/3AFMM7CRDCQNS)を比較できる。[集計方法と再現手順](../experiments/stance-v1.15/README.md)も参照。標準版は v1.7 のまま。

[v1.16 のPC検証](../experiments/box-v1.16/README.md)では、ネオーでパンドラの箱を引いた後、循環に必要なカードを集めながら報酬の追加を絞る。シード `3Q8H2M6MISKIU` では、内なる平和＋と噴火＋で3周、続けて内なる平和＋とかんしゃくで11周して心臓を倒した。各周でカードの所在と構えが戻り、HPとエナジーを維持したことを行動記録から確認できる。PCでの再現には `uv run --locked python -m scripts.check_box --seed 3Q8H2M6MISKIU` を使う。対象の抽選条件と序盤の到達率低下は実験記録に記載した。

## 過学習を調べる

グラフで「公開時」「固定シード」「新規抽選」を切り替えられる。固定シードは同じ初期条件で不具合を探すために使う。新規抽選はモデルと先読み条件を確定した後に一度だけ引き、同じ初期条件で旧版と新版を比べる。[v1.7 の全結果と再現手順](../experiments/generalization-v1.7/README.md)に抽選記録と各ランの操作を保存した。公開後に見たシードは次回の新規評価には使わない。

`master` への push とプルリクエストでは [CI](https://github.com/stdll00/Stsbot/actions/workflows/ci.yml) が別途、4キャラを固定と新規の両方で短く検査する。毎回の抽選記録、操作列、集計は Actions の `seed-audit` に30日間残る。件数が少ないため、成績の上下だけで合否を決めない。シードの重複、記録の欠落、違法手、再生時の結果の食い違いは失敗として扱う。サイトには公開時に記録した比較と追加の検証結果を残し、短い検査のたびに数値が動くことを防いでいる。

次の33階評価モデルの学習には `uv run --locked python -m scripts.mixed_city runs/mix-01` を使う。新しい出力先なら新規ランを抽選する。中断時は同じ出力先に `--resume` を付ける。固定データと新規データの重みは半分ずつで、同じランから派生した戦闘をすべて同じ区分に置く。検証用で候補を選んでから最終テストを行う。アイアンクラッドは別の方策と鍵・生存判断を使うため、この学習の対象は残り3キャラ。アイアンクラッドも通しプレイの固定・新規評価に含まれる。

## 自動公開

`master` に push すると [Stsbot Pages](https://github.com/stdll00/Stsbot/actions/workflows/pages.yml) が4キャラのモデルとサイトを生成する。モデルのハッシュ、掲載した比較結果、ブラウザ用の推論、WebAssembly の通し再生を検証してから、GitHub Pages に配信する。ビルドや検証に失敗したときは直前の公開版が残る。

配信前には生成物を Chrome で開き、幅320〜1,280ピクセルでの数値のはみ出し、歴代グラフの全項目、比較例の再生を検査する。保存例の分岐点を開くだけで推論用の重みを取得していないことも確認する。ローカルでは Chrome と生成済みの `runs/advisor-site` がある状態で次を実行する。

```sh
npm install --prefix runs/site-test --ignore-scripts --no-audit --no-fund playwright-core@1.66.1
node scripts/check_mobile.mjs
```

配信後はトップページとモデル一覧のコミットが一致することを自動確認する。更新履歴の末尾から公開中のソースに移動できる。同じコミットを再公開するときは Actions の「Stsbot Pages」から `master` を指定して手動実行できる。`github-pages` 環境は `master` からの配信を許可している。設定画面には従来の `gh-pages` が残っているが、こちらへの追加の push は不要。古い配信ファイルを push すると旧版に戻る可能性がある。

## 公開中のモデルを更新する

1. [scripts/model_versions.py](../scripts/model_versions.py) の `MODELS` で公開版、`ALTERNATE` で旧版の重み、`current_search` でキャラ別の先読みと補助を指定する。アイアンクラッドは grouped を ONNX に書き出す。サイレントの v1.17 は engines と planner/value.npz を使う。v1.3〜v1.7 は共通の city-route を使う。v1.4 から終盤用の late.npz、v1.5 から第3幕用の act3.npz、v1.6 から第2幕ボス用の city.npz を追加した。ディフェクトとウォッチャーは keyed と paired、v1.7 専用の第2幕ボス評価モデルを配布する。ブラウザは選択したキャラの npz のみを必要に応じて読み込み、SHA-256 を検証する。
2. 更新するキャラの旧版を JSON の `previous` へ移し、`models` に版、公開日、ファイル名の拡張子を除いた `family`、元の npz の SHA-256 を記入する。Windows では `Get-FileHash -Algorithm SHA256` で求められる。英字は小文字で記入する。`example` は新モデルが終盤まで進んだことをブラウザで確認した表示用シード。
3. `history` の先頭に公開日・キャラ・版を合わせた `live` の項目を追加する。複数キャラは `hero` に配列で記載し、全員に共通する変更だけを `all` とする。一部だけを更新したら旧版の `retired` 配列に更新したキャラを加える。全員の更新が済んだら `retired` を外し、旧版の状態を `past` にする。戦績画面では最新の `live` の成績を比較する。グラフには同じ単位の指標を使う。
4. `python -m scripts.model_versions` と `python -m pytest -q tests/test_model_versions.py` で一致を確かめる。更新した重みと設定、比較結果をまとめて `master` へ push し、配信後に `#versions` とランデモを開いて確認する。

ブラウザの集計単位はキャラ・版・シード。最初の4キャラ公開時の記録には版がないので、同じ重みの v1.0 として読み取る。既存の保存キーはそのまま残す。[新旧比較](https://stdll00.github.io/Stsbot/#compare)では旧版・公開版の順に実行し、再生時に手動で介入した後もそれぞれの版を使う。比較ランは通常の戦績に含めない。

[v1.2 の比較記録](../experiments/browser-v1.2/README.md)では公開構成に合わせ、PC 側で paired は `--no-assist`、keyed は `--strategy keys` を使う。配信用のファイルを生成後、`python -m scripts.check_students` で新旧両版の推論を PyTorch と照合する。配信後に `#compare` の保存例から分岐点と鍵判断を開けることも確認する。

[v1.3 の比較記録](../experiments/browser-v1.3/README.md)では新旧とも `--strategy keys` を使用した。PC はガイドが選んだ手に候補を絞り、ブラウザは手動介入できるよう元の候補と評価値を残す。鍵の取得補助が働くときは、鍵を逃さない候補の中から再度選ぶ。

[v1.4 の比較記録](../experiments/browser-v1.4/README.md)では、連戦の開始時に先読みを使うか決め、心臓戦では専用の重みを使う。公開する構成は `models.silent.search` の SHA-256、山札の数、ターン数、しきい値で特定する。手動介入後も同じ連戦では最初の判断を引き継ぐ。

自動公開では `python -m scripts.check_late` が50階に届いた全件の記録を再生する。さらに `python -m scripts.check_students` がブラウザ用の先読み処理で選んだ手と、PC で試した仮の戦闘の入力・出力を確認する。続く `node scripts/check_pages.mjs` が同じ分岐を WebAssembly で再現し、観測・イベント・終了状態の一致と元の局面が変化していないことを検証する。

[v1.5 の比較記録](../experiments/browser-v1.5/README.md)では、同じ4万シードのうち34階に届いた全件を `python -m scripts.check_act3` で再生する。先読み後の最終手が鍵を放棄しないことも検査する。エリート戦の途中で手動介入した場合、戦闘開始時の判定を同じ階の間だけ引き継ぐ。

[v1.6 の比較記録](../experiments/browser-v1.6/README.md)には、33階のボス戦を先読みする条件と歴代グラフの元データを掲載した。`python -m scripts.check_city` で予測値と保存した行動を検証する。グラフは [scripts/version_stats.py](../scripts/version_stats.py) で集計し、`versions.json` の `benchmark` と一致することをテストする。

[v1.7 の4キャラ比較](../experiments/browser-v1.7/README.md)では、直前の版を `previous`、それ以前を `archive` に残した。サイレントは v1.3〜v1.6、ディフェクトとウォッチャーは v1.2 との比較で、共通の重みと戦術を使う32階までの行動を再利用する。33階の最初の判断で状態と合法手を照合する。共通区間を変えたら `web/compare.mjs` の `sharedDecisions` とテストも更新する。

各キャラの `examples` には、直前の版と公開版の順で2ランを格納した JSON を gzip 圧縮し、展開後の SHA-256 を記入する。過去の例は `to` で当時の版を指定する。保存済みの評価値を使って再生し、介入時にはその版のモデルを読み込む。アイアンクラッドの通常のランでも、推論後に各手の評価値を保存するので再生時の再計算は不要。

PC では例として `uv run --locked python -m scripts.play_browser 3H74TA5CJIS4R --character defect --compare v1.2` を実行する。公開した旧版の比較を再現する場合は `--version` で比較先も指定する。

## README の心臓撃破率バッジ

[バッジ](../README.md)の画像はリポジトリに置かず、`master` への push のたびに Stsbot Pages が作り直して `badges/<キャラ>.svg` に配信する。数値は[生成スクリプト](../scripts/heart_badges.py)の `SOURCES` に指定した記録から、心臓撃破数とネオー開始の全ラン数を数える。配信には十数分かかり、GitHub の画像キャッシュでさらに数分遅れることがある。ビルドに失敗したときは直前のバッジが残る。

各キャラの評価は版もシードも異なるので、バッジ同士の差をキャラの強さの比較には使わない。サイレントとディフェクト、ウォッチャーは PC での検証結果で、ブラウザ版や既定の方策の成績ではない。

別の評価に切り替えるときは `SOURCES` の記録を変え、README のリンク先もその実験に合わせる。リンクの不一致は `tests/test_model_versions.py` が検出する。手元では `python -m scripts.heart_badges` で `runs/badges/` に出力して確認できる。

## PC での検証結果だけを追加する

`models` は変えず、`history` に `research` の項目を追加する。画面・データ更新だけで学習済みモデルの版を上げない。検証中の版は公開版と区別して管理する。掲載時は評価対象、比較する戦術、標本数、単位を明記する。同一のシード群を使った比較は合算しない。途中局面からの勝率とネオー開始の通し勝率は別々に扱う。
