# Stsbot

<!-- heart-badges -->
**A20H 心臓撃破率**（撃破数 / ネオーからの全ラン数）・ [ブラウザ版 v1.7 の4キャラ比較](experiments/browser-v1.7/README.md)

[![アイアンクラッド 92.5%（925 / 1,000）](docs/badges/ironclad.svg)](experiments/browser-v1.7/README.md)
[![サイレント 0%（0 / 200,000）](docs/badges/silent.svg)](experiments/browser-v1.7/README.md)
[![ディフェクト 0%（0 / 3,072）](docs/badges/defect.svg)](experiments/browser-v1.7/README.md)
[![ウォッチャー 0%（0 / 3,072）](docs/badges/watcher.svg)](experiments/browser-v1.7/README.md)
<!-- /heart-badges -->

[AIの戦績](https://stdll00.github.io/Stsbot/) ・ [モデルの更新履歴](https://stdll00.github.io/Stsbot/#versions) ・ [新旧モデルを比較](https://stdll00.github.io/Stsbot/#compare) ・ [自動公開の手順](docs/model-versions-ja.md)

[ネオーを比較](https://stdll00.github.io/Stsbot/) ・ [カード報酬](https://stdll00.github.io/Stsbot/#card) ・ [ボスレリック](https://stdll00.github.io/Stsbot/#boss) ・ [強化](https://stdll00.github.io/Stsbot/#upgrade) ・ [削除](https://stdll00.github.io/Stsbot/#remove) ・ [ランデモ](https://stdll00.github.io/Stsbot/#demo)

初代 Slay the Spire の 4 キャラで学習・評価・対戦の再生ができる Python Bot。[Apotheosis v1.6.0](https://github.com/StS-Apotheosis/Apotheosis/releases/tag/v1.6.0) のシミュレーターと PyTorch を使う。ゲーム本体や GPU は不要。Steam 版の操作には未対応。[先行研究と設計の背景](docs/research-ja.md)も参照。

[試した実験の採否と、途中で止まっている実験](docs/experiment-outcomes-ja.md)を一覧にした。[開発方針と次の課題](docs/strategy-ja.md)に、キャラごとの教師の選び方、採用した判断とその根拠、勝率の読み方、Act 3 の敗戦分析の進め方をまとめた。実行コマンドは[学習と検証の手順](docs/a20-ja.md)を参照。

## サイレント A20H で心臓を9割撃破する

[公開モデルの読み取り部分を固定し、行動の採点部分を自作した方策](experiments/silent-transfer/README.md)が、**未使用の1,024開始で938回（91.6%）心臓を撃破した**。同じ開始で教師の公開モデルは939回。先読みは使っていない。

[Apotheosis の公開モデルを手元で検証](experiments/silent-upstream/README.md)し、**未使用の1,024開始で939回（91.7%）心臓を撃破した**。先読みは使っていない。これが上の方策の教師になっている。どちらも動かすには別環境のエンジン2.0.0が必要で、既定の方策は変えていない。

## サイレントで A20H の先読みを試す

[カード報酬の先読み](experiments/silent-rewards/README.md)では、今のカードを取った場合と見送った場合を、次の報酬を選んで戦うところまで比べる。`rewards` は公開情報から複数の未来を試す。検証用の `card_rng` は実シードのカード乱数だけを残す。[心臓を倒したランの比較画面](experiments/silent-rewards/index.html)を保存して開くと、47階で Deadly Poison を取り、予測どおり48階で Backflip+ を取った例を確認できる。Astra で選択前に確認するには、新しいA20セッションに `--review-rewards` を付ける。

```sh
python -m scripts.silent_reward_report --game 2YQN4WG9KC3WH --mode card_rng --html runs/cards.html
```

同じ未選別の4,096シードで、心臓撃破は既存の `combined` と `rewards` が0件、`card_rng` が1件。過去の勝ちを失う例もあり、勝率の改善は確認できていない。

複数の仮想プレイからカード選択を学習し、エリートへ進む前に経路を比較する。Python 版で戦闘を既存モデルに任せ、未選別の32,768ランを比較すると、第3幕到達は1,270件から1,411件、心臓撃破は0件から2件になった。ネオーのボスレリック交換時には撃破が2件から0件に減った。**別の32,768ランで再検証すると、補正なし、カードと経路の補正あり、さらに心臓戦も先読みする条件のいずれも2勝**だった。勝率の改善はまだ確認できず、既定モデルは据え置いた。

次は既存戦闘モデルで勝てた例と、5階で進路を変え、心臓戦で先読みして勝てた例。[条件別の成績と再現手順](experiments/silent-forecast/README.md)に失った勝ちも記録した。

```sh
python -m scripts.silent_forecast combined --game 2TTPC1D7SUD7M
python -m scripts.silent_forecast heart --game 4RW3ZZQK0ZKQN
```

[第3幕の連続ボスを先読みする実験](experiments/silent-double/README.md)では、2戦目に持ち込むHPとポーションも評価する。`guarded` は既存モデルで勝てる手順が見つかると元の手を維持する。独立した32,768ランで第3幕突破は61件から69件、心臓到達は23件から24件に増えた。心臓撃破は両方とも同じシードの1勝だった。

```sh
python -m scripts.silent_forecast guarded --game 51WGFLTPAWLD2
```

## サイレントで次のカード報酬まで選び直す

[連続するカード報酬の実験](experiments/silent-pairs/README.md)では、取得と見送りの両方から次の報酬まで進み、そこで再び選んで終局を比べる。戦闘を既存モデルに固定し、学んだ判断を公開情報だけで使うと、未選別の262,144ランで50階到達は5,554件から5,901件に増えた。**心臓撃破は新規1勝・喪失1勝で両方とも6勝**だった。[比較画面](experiments/silent-pairs/search/index.html#4GIBUS1MTJAW8/128)で、13階に Flying Knee を取って勝った例と、10階に Poisoned Stab を取って勝ちを失った例をたどれる。既定の方策は維持した。

```sh
python -m scripts.silent_pairs --game 2YQN4WG9KC3WH --sample-floor 24 --draws 64 --output-dir runs/pairs
python -m scripts.silent_pairs --game 2B8WI9GC8RM5U --retry --output-dir runs/pairs
python -m scripts.silent_pairs_play compare --game 4GIBUS1MTJAW8 --explain
python -m scripts.silent_pairs_play paired --data experiments/silent-pairs/development/fold-3 --game K5D4MWZMJM6I --explain
```

## サイレントの重要な判断だけを Astra に任せる

[途中から再開できる実験用コマンドと判断記録](experiments/silent-copilot/README.md)を追加した。通常の手は既存モデルと先読みで進め、致死の恐れやデッキの軸を決める場面で停止する。A12・A17・A20 の計6ランでは、選択肢が複数ある2,139手のうち1,973手（92.24%）を自動化した。同じシードで比べた心臓撃破は、全自動と Astra 併用のどちらも0/6だった。

[戦略モード `--strategy`](experiments/silent-strategy/README.md)では、アクロバットや恐怖を取るかをデッキと一緒に確認し、ボス戦は指定したターンの保留操作まで Astra が担当できる。A20H の既存の敗戦を再生し、心臓戦の最初の6ターンだけ介入すると HP9 で撃破した例を収録した。

[戦闘の先読み `--tactics`](experiments/silent-strategy/tactics/README.md) は、第1・2幕で同じ仮想の引きを使って初手を比較し、捨て札を活かせるときはアクロバットの取得も提案する。A20H の同じ512シードで第2幕到達は195戦から211戦、突破は29戦から30戦。心臓撃破は両方とも0戦だった。

[デッキ構築の補正 `--deck`](experiments/silent-deck/README.md) は、サイレント A20H の報酬、削除、強化、変化で提案を変えた理由を記録する。戦闘モデルを固定した4,096組で第2幕突破は159戦から184戦へ。心臓に到達した4戦はすべて敗れたが、うち2戦で実際の引きを使った事後探索による勝ち手順を保存した。

[サイレント A20H の心臓戦 `--heart`](experiments/silent-heart/README.md) は、既存モデルの勝ち筋を確認してから、被弾と毒・防御の準備を3ターン先まで比較する。調整後に初めて使った心臓戦57件で従来1勝、新版5勝。ネオーからの新規32,768戦で1勝し、全自動で再現できるコマンドと判断記録を収録した。

[盾と矛の先読み `--shield`](experiments/silent-shield/README.md) を追加すると、A20H の第4幕で残りHPとポーションも評価する。検証用60戦で心臓到達は18戦から28戦に増え、撃破は1戦から2戦になった。新たに勝てた4521番をネオーから自動で再現できる。

## サイレントで A0 を遊ぶ

Python 版に[サイレント A0 専用の方策](experiments/silent-a0/README.md)を追加した。先読み付きで未使用の256シードを試すと、**第3幕突破は109戦（42.6%）、心臓撃破は10戦（3.9%）** だった。先読みなしの同じ1,024シードで前回候補と比べると、第3幕突破は228戦から352戦に増えた。第1幕突破は972戦から916戦に減り、序盤の生存には課題が残る。

次の例は心臓を撃破したシード。1行目は先読み付きで公開版と比較し、2行目は先読みなしでプレイする。シードを差し替えて別のランも試せる。

```sh
python -m scripts.silent_ascent_eval --game 2X35EV6090LZK
python -m scripts.silent_ascent --game 4Z8883R2KZSYF --device cpu
```

[サイレント A0 の追加実験](experiments/silent-wave/README.md)では、先読みなしの同じ2,048ランで第3幕突破が `a0` の677回から、ポーションを温存して幽霊議会を断る `wave` で801回、ボスレリックの選択を学習して店と覆面の盗賊の判断を変えた `wave2` で875回（42.7%）に増えた。心臓撃破は49 → 58 → 76回。上の1行目では `--game` の前に `wave2_spear`、2行目では `wave2` を指定すると試せる。

## 心臓戦の判断を自動で学習する

[心臓戦の自律学習](experiments/heart-learning/README.md)では、ウォッチャーの保存戦で
勝ち手順と負け手順を再生し、公開情報から局面を評価するモデルを学習する。
開発群の敗因と推論量から次の実験を選び、成績が改善した候補だけを新規シードで検証する。
ブラウザ版の成績とは別に集計する。

```sh
uv run --locked python -m scripts.heart_learning develop --rounds 9
```

## ウォッチャーの心臓戦に勝ち筋はあるか

[保存済みの心臓戦676戦](experiments/watcher-lines/README.md)のうち、**[勝ち手順を再生できたのは294戦](experiments/watcher-lines/resources-wide.md)**。[初手から全合法手をたどると必ず死亡する戦闘](experiments/watcher-lines/resolution.md)が44戦あり、338戦は未確定。ここには保存した山札順を使う事後探索も含む。[公開情報だけでの比較](experiments/watcher-lines/forks.md)では従来28勝、探索幅を倍にすると32勝。いずれも心臓到達後の成績。

[別の131,072ランでの検証](experiments/watcher-fresh/README.md)では心臓に到達した372戦のうち、**184戦に勝ち手順があり、27戦は全手順で死亡、161戦は未確定**。公開情報による主比較では通常幅と倍幅がともに15勝で、7戦ずつ勝敗が入れ替わった。[初ターンの判断を修正すると、その後を通常の探索に任せて勝てた例](experiments/watcher-lines/resources.md)もシードから再生できる。

通常幅で負けた新規357戦のうち、全手順での死亡が当時確認済みだった12戦を除き、[345戦で40,504通りの変更を試した](experiments/watcher-fresh/single.md)。**57戦で1手だけ変えて勝てた**。このうち[公開情報を使う別の3方策が勝てる手を提案した](experiments/watcher-fresh/advice.md)のは17戦。提案を採用するタイミングを決めて372戦で試すと、通常の15勝に対して10〜17勝だった。既定の方策は維持している。

## 戦闘を最後まで先読みする

`--strategy deep` を指定すると、ディフェクトとウォッチャーの戦闘で、候補の手をそれぞれ戦闘の終わりまで仮の山札で進めて比べる。同じ1,536シードの A20H で、[ウォッチャーの第3幕進出は477件から957件、心臓撃破は0件から3件](experiments/deep-battles/README.md)になった。撃破数の差は、この組の比較だけではまだ偶然の範囲に入る。ディフェクトの第3幕進出は1,024シードで209件から330件に増えたが、心臓撃破は両方0件。既定ではオフ。1ランにCPU 1コアで40〜50秒かかる。

```sh
uv run --locked python -m stsbot.a20 heart --character watcher --strategy deep --seed 770032 --start 893
```

## ディフェクトのデッキ構築とボス戦

Python の `--strategy defect-act1` では、[第1幕ボスに合わせたデッキ構築](experiments/defect-act1/boss/README.md)と[撃破後のカード選択](experiments/defect-deck/README.md)に加え、鍵を取る経路と焚き火での判断を調整し、特定のボス戦で1ターン先を読む。[各難度1,024ランの比較](experiments/defect-beyond/README.md)では、A0 の第3幕突破が287件から423件に、A20 の第2幕ボス撃破が175件から214件に増えた。A20 の第3幕突破は2件のままだった。

さらに、A0 の[第2幕ボス報酬と第3幕の店](experiments/defect-city/README.md)を改善した。第2幕ボス撃破後の同じ局面でカード取得とスキップを試し、第3幕を突破できたかどうかで選択を学習した。別の1,024シードで前回版と比較すると、A0 の第3幕突破は440件から447件だった。新たに74件で勝ち、67件で勝てなくなった。A20 は連戦の突破が増えなかったため前回版の判断を維持した。

A0 の[第3幕ボス戦](experiments/defect-summit/README.md)では、報酬を比較したときの対戦記録から次ターンの勝率を予測するモデルを学習した。新たな1,024シードで、ボス突入までの行動をそろえて比較した。第3幕突破は428件から447件（41.80% → 43.65%）。3種類のボスすべてで勝利数が増えたが、差にはまだ不確かさがある。

[A20HでPR #3とPR #5を比較](experiments/defect-heart/README.md)すると、同じ3,072シードで第3幕進出は553件から641件、第4幕進出は4件から12件に増えた。PR #5の12件はすべて盾と矛で敗れ、心臓撃破は両戦略とも0件だった。

[盾と矛と心臓戦の3ターン先読み](experiments/defect-endgame/README.md)は `scripts.defect_act1 play --endgame` で試せる。開発・設定選択用の8,192ランでは心臓到達が2件から5件に増えた。設定を固定した後の1,536ランでは第4幕に進んだ6件すべてが盾と矛で敗れた。[ボスレリックの選択を変えた別の4,096ラン](experiments/defect-relics/README.md)でも両条件とも心臓撃破は0件で、通常の `defect-act1` はPR #5の方策を維持した。

## 低アセンションの勝率と段階学習

[A0〜A20 の評価と実験記録](experiments/ascension/README.md)では、公開版のアイアンクラッドが A0 と A1 で各128回すべて心臓を撃破した。ウォッチャーの A1 は4 / 128回。別の256シードで第3幕ボスの先読みを試すと、通常クリアは90 → 109回に増え、心臓撃破は3 → 2回だった。段階学習と A20 固定学習のどちらでも心臓撃破率の改善は確認できず、既定の方策と重みを維持した。

## RTX 4070 で約 5 時間追加学習したモデル

同じ 1,000 シードで比較すると、ウォッチャーのモデル単体で Act 3 到達が **4 回から 95 回**、ディフェクトの先読み付きで **75 回から 112 回** に増えた。サイレントはモデル単体の平均到達階が 16.99 階から 21.48 階に伸びたが、先読み付きの Act 3 到達は 24 回から 20 回に減った。アイアンクラッドの心臓撃破は前回版 925 回、今回版 924 回、公開教師 923 回で僅差だった。

モデル指定を省略したときの挙動は維持している。[キャラ別の結果、並列化の実測、学習手順](experiments/five_hour/README.md)を参照。次の例ではアイアンクラッドに前回版を使う。

```sh
python -m stsbot.a20 heart models/a20/grouped.npz --strategy survival
python -m stsbot.a20 heart models/a20/defect/refined.npz --character defect --strategy adaptive
python -m stsbot.a20 heart models/a20/watcher/refined.npz --character watcher --strategy none
python -m stsbot.a20 heart models/a20/silent/refined.npz --character silent --strategy adaptive
```

## 前回の RTX 4070 でのキャラ別学習

アイアンクラッドは同一の100シードで旧版90勝、新版94勝、公開教師94勝。残る3キャラは新しいシードで各400ランを比較し、戦闘コスト予測を追加すると、Act 3到達がディフェクトで28→31回、ウォッチャーで8→14回、サイレントで5→11回になった。3キャラの心臓撃破はいずれも0回。既定のモデルは維持している。[全結果、モデルの選び方、GPUでの再学習方法](experiments/individual/README.md)を参照。

```sh
python -m stsbot.a20 heart models/a20/grouped.npz --strategy survival
python -m stsbot.a20 heart models/a20/defect/forecast.npz --character defect
python -m stsbot.a20 heart models/a20/watcher/individual.npz --character watcher
python -m stsbot.a20 heart models/a20/silent/individual.npz --character silent
```

## 全 4 キャラで A20H の心臓撃破を確認

**ディフェクトがパンドラの箱なしで [心臓を撃破](experiments/characters/adaptive/defect-win.jsonl)した。** ネオーで最大 HP ＋10% を選び、3 色の鍵を集め、14 ターンで心臓を倒した。追加学習後に敗戦を調べてルールを調整した開発例。調整後に未使用のシードで各 300 ランを試したところ、ディフェクト、ウォッチャー、サイレントの撃破は計 0 / 900 だった。[検証結果と再現手順](experiments/characters/adaptive/README.md)を参照。

| キャラ | 戦略 | 評価シード / インデックス | 残り HP |
| --- | --- | ---: | ---: |
| [アイアンクラッド](models/a20/heart.jsonl) | 転移学習モデル単体 | 2026 / 0 | 145 |
| [ディフェクト](experiments/characters/adaptive/defect-win.jsonl) | `adaptive` | 2033 / 187 | 14 |
| [ディフェクト](experiments/characters/ascent/defect.jsonl) | `ascent` | 2026 / 294704 | 13 |
| [ウォッチャー](experiments/characters/ascent/watcher.jsonl) | `ascent` | 2026 / 126125 | 36 |
| [サイレント](experiments/characters/ascent/silent.jsonl) | `ascent` | 2026 / 499389 | 12 |

従来の [`ascent` の 3 勝](experiments/characters/ascent/README.md)では、パンドラの箱から得られるデッキを選別した。

```sh
# ネオーから AI にプレイさせる
uv run --locked python -m stsbot.a20 heart --character defect --seed 2033 --start 187
uv run --locked python -m stsbot.a20 heart --character defect --strategy ascent --start 294704
uv run --locked python -m stsbot.a20 heart --character watcher --strategy ascent --start 126125
uv run --locked python -m stsbot.a20 heart --character silent --strategy ascent --start 499389
```

## アイアンクラッドの転移学習モデル

アイアンクラッドの転移学習モデルは補助なしで 100 ラン中 95 回心臓を撃破した。[CI の実測値](https://github.com/stdll00/Stsbot/actions/runs/49935134413)は平均到達 55.80 階、Act 4 到達 97 回。評価シード 2026 のインデックス 0〜99 を使用し、[全行動記録](experiments/ironclad/records.jsonl)を再生して検証した。

**アイアンクラッドの心臓撃破率は同じ 1 万シードで 92.61% → 92.72% に改善した。** 転移学習のみで 9,241 勝、鍵の取得補助で 9,261 勝、さらに致死手や停滞を避ける新しい既定の `survival` で 9,272 勝。Apotheosis は 9,381 勝。同じ敗戦記録を開発にも使っている。[比較表と再生手順](experiments/ironclad/survival/README.md)と[敗因の分析](experiments/ironclad/losses/README.md)を参照。

[5 時間の追加学習](experiments/ironclad/comparison/README.md)の検証最良モデルと最終モデルも同梱した。追加学習版は補助なしで 9,254 勝。元の重みとの差は統計的に明確ではなかった。

アセンション 20 でネオーから開始し、戦闘、報酬、ルート、イベント、店、休憩所などを自動で選ぶ。目標は Act 4 の心臓撃破。[uv](https://docs.astral.sh/uv/) を使い、リポジトリのルートで実行する。初回は依存パッケージをダウンロードする。Linux x86_64、Python 3.12、CPU で動作確認済み。

```sh
uv sync --locked
# 記録済みの勝利をシミュレーターで再現する
uv run --locked python -m stsbot.a20 replay models/a20/heart.jsonl

# AI 自身に新しくプレイさせる
uv run --locked python -m stsbot.a20 heart --seed 2026 --start 0
```

上で再生したアイアンクラッドの勝利記録は評価シード 2026 のインデックス 0。鍵を 3 個集め、57 階で心臓を倒した。1,090 手、残り HP 145、違法手 0。再生時には AI を使わない。

新しいモデルは、Apotheosis の `pi3c10` の盤面を読み取る部分を固定し、行動の採点部分を独自に学習した。`heart` では初回に公開モデル一式（約 50 MB）を取得する。教師の方策や価値判定の重みは読み込まない。CI では 100 ランの行動記録を再生し、心臓撃破率と各ランの結果を成果物 `a20h-transfer-100` に保存する。[学習と検証の手順](docs/a20-ja.md)も参照。

## 同じ 1 万シードで Apotheosis と比較する

[GitHub Actions の A20H vs Apotheosis](https://github.com/stdll00/Stsbot/actions/workflows/compare-a20.yml) を手動実行すると、そのコミットの転移学習モデルと教師 `pi3c10` が各 10,000 ランを行う。アイアンクラッド、A20、探索なしで両者の条件をそろえる。通常の push 時の 100 ランと定石探しで使ったシードは含めない。

完了時のサマリーには、両者の心臓撃破率、勝率差、片方だけが勝った件数、両側の正確 McNemar 検定が出る。成果物 `a20h-paired-10000` に各シードの比較表と行動記録を保存する。[評価条件と追加学習の手順](docs/a20-ja.md#教師と同じシードで比較する)も参照。

## 4 キャラで学習・評価する

キャラを省略するとアイアンクラッドを使う。他の 3 キャラの `heart` は、2 段階の追加学習を行った `paired.npz` と `adaptive` が既定。序盤では HP と経路を重視し、Act 2 以降は上の勝利例で使った戦闘・報酬選択を取り入れる。

**Act 2 の判断を改善した。** モデルの重みを固定し、ポーションの使用、取り巻きへの攻撃、アーティファクトの解除などを変えた。評価シード 2042 で初期デッキを選別せず各 500 ランを比較した。Act 3 到達はディフェクトが 35 → 49 件、ウォッチャーが 9 → 15 件、サイレントが 8 → 9 件。両設定とも Act 4 到達と心臓撃破は 0 / 1,500。[全組の結果と敗戦の再生手順](experiments/characters/city/README.md)を参照。

**追加学習の効果**は、評価シード 2033 のインデックス 0〜299 を使って調べた。旧設定の `specialist.npz` ＋ `specialist` と追加学習・停滞対策後の `paired.npz` ＋ `adaptive` を比較した。

| キャラ | 指定値 | Act 2 到達 | Act 3 到達 | 平均到達階 |
| --- | --- | ---: | ---: | ---: |
| ディフェクト | `defect` | 219 → 239 | 8 → 23 | 23.47 → 25.92 |
| ウォッチャー | `watcher` | 135 → 147 | 7 → 11 | 18.56 → 20.36 |
| サイレント | `silent` | 122 → 167 | 3 → 3 | 17.81 → 20.87 |

ディフェクトの長期戦対策と心臓戦の評価はこの 300 件の敗戦を見て調整した。撃破はディフェクトの 1 件。[30d0960](https://github.com/stdll00/Stsbot/commit/30d0960) で評価シード 2035 を使うと、Act 3 到達は表の順に 23 件、9 件、7 件で、Act 4 到達は全キャラ 0 件だった。[全ランの結果](experiments/characters/adaptive/final.csv)、[重みとルールを分けた比較・敗因の分析](experiments/characters/adaptive/README.md)、[従来のモデル](experiments/characters/specialist/README.md)、[追加学習の手順](docs/a20-ja.md#2-つの戦略を比較して追加学習する)を参照。

```sh
# 追加学習したモデルと補助を使う
uv run --locked python -m stsbot.a20 heart --character defect --seed 2033 --start 187
uv run --locked python -m stsbot.a20 replay runs/a20/defect/heart.jsonl --model models/a20/defect/paired.npz
uv run --locked python -m stsbot.a20 eval models/a20/defect/paired.npz --character defect --strategy adaptive --episodes 100
# サイレントの新モデル単体でプレイする
uv run --locked python -m stsbot.a20 heart --character silent --strategy none
```

## プレイ中にブラウザで相談する

[Stsbot](https://stdll00.github.io/Stsbot/) でネオーのボーナス・代償・ボスをゲーム画面に合わせると、アイアンクラッド A20H のモデルが候補を順位付けする。カード報酬・ボスレリック・強化・削除の画面では、現在のデッキとレリックを直接編集するか、PC 版の `IRONCLAD.autosave` を読み込める。入力内容はブラウザ内に保存する。ファイルは送信も変更もしない。セーブ後の変化は手で修正する。

### ランデモ

[ランデモ](https://stdll00.github.io/Stsbot/#demo)では、ネオーから 56 階の心臓戦まで 1 ランを通して観られる。階の選択と再生バーで途中から再生でき、一時停止、1 手送り、1 手戻し、0.5〜8 倍速に対応する。各場面のデッキとレリックも確認できる。

「次の報酬」でカード報酬へ移動する。「報酬だけ」を選ぶと、取得したカードと見送った候補を順に確認できる。下の一覧から各場面に戻ることもできる。全 29 回のうち 19 回は 1 枚を取得し、10 回はすべて見送った。報酬を開かずに立ち去った場合には、モデルは報酬を開くかどうかを採点する。個別のカード評価はその画面で選べる場合にだけ表示する。

「ルート」を開くと各 Act の地図に緑で選択経路、金色で再生位置を表示する。分岐で見送った部屋と「？」マスの到着先も見られる。「回復・休憩」には実際の回復量、最大 HP の増加、休憩所での選択を記録する。敵の「？」の補足にはシミュレーターの現在の行動（`intents` の `NOW`）を使う。

初期ランのシードは `45GQMYXH920N6`。[プレイ記録](experiments/five_hour/ironclad-previous.jsonl.gz)の評価シード 2026、インデックス 12000 に対応する。[ビルド時](scripts/run_demo.py)に Apotheosis で全 1,362 手の盤面を再現し、再生時に 8 層の Transformer と `grouped.npz` の各場面用の重みで行動を採点する。実際の選択と推論が一致することを確認して次の盤面に進む。

英数字のシードを入力して「このシードで実行」を押すと、[Apotheosis のシミュレーター](https://github.com/StS-Apotheosis/Apotheosis)を WebAssembly で動かし、端末内で選んだキャラの A20H ランを生成してから再生する。相談用デッキは使わない。入力の処理用に Pyodide 0.27.7 と NumPy を jsDelivr から読み込む。処理時間は端末によって異なる。別のランへの切り替えや画面を離れると計算結果は消える。実機と条件やバージョンが違えば進行も変わり得る。

「戦闘を比較」では同じランの 1・5・11・16・33・56 階の戦闘を個別に再生できる。[戦闘データ](scripts/combat_demo.py)には初手ごとに 3 通りの展開を用意した。初手を変更した場合、以降はモデルが次の手を選ぶ。変更は通し再生には影響しない。

### 攻略相談での推論と実測の違い

- 推論には Apotheosis の盤面エンコーダーと [grouped.npz](models/a20/grouped.npz) の非戦闘用の重みを使う。カードやレリック単体の埋め込みをビルド時に用意し、入力ごとにブラウザで数値情報と組み合わせ、8 層の Transformer と行動の採点を ONNX Runtime Web で実行する。初回の転送量は約 50 MB。評価値は手の優先度を表す。
- 場面・Act 別の代表局面でマップやイベント履歴などを補う。ネオーでは初期状態を使う。ポーションは空で、レリックのカウンター、瓶詰め、成長したカードの数値は未反映。デッキは最大 100 枚で、同名の同じ強化状態は 10 枚まで。対象は Act 1〜3。Steam 版を操作する機能はない。
- [比較記録](web/trials.json) は評価シード 2026 の [既存ラン](experiments/five_hour/ironclad-previous.jsonl.gz) から、ネオーはインデックス 12000〜12199 の 200 件、Act 1 ボスレリックは 12600〜12699 のうち到達した 98 件を使った。各シードで候補を一つずつ選び、以降を同じ `grouped.npz` と `survival` に任せた。配列は候補 ID、代償 ID、心臓撃破の成否を表す。他の候補との差は同一シード内の撃破率の差を平均したもの。少数例を含み、手入力した局面の勝率を示すものではない。

### ビルドと照合

リポジトリのルートで次を実行し、[プレビュー](http://127.0.0.1:8992/)を開く。Python 版と WebAssembly 版の選択と評価値を攻略相談 14 件、通し再生と戦闘比較の全局面で照合し、初手の各分岐から最後まで進めることを検証する。

```sh
rustup target add wasm32-unknown-unknown
npm install --prefix runs/advisor --ignore-scripts --no-audit --no-fund onnxruntime-web@1.22.0
uv run --locked --with onnx==1.17.0 python -m scripts.build_pages
uv run --locked python -m scripts.check_advisor
node scripts/check_pages.mjs
uv run --locked python -m http.server 8992 --bind 127.0.0.1 --directory runs/advisor-site
```

[公開サイト](https://stdll00.github.io/Stsbot/)は `gh-pages` ブランチのルートから配信している。更新時は検証済みの `runs/advisor-site/` の中身を `gh-pages` のルートに反映し、`.nojekyll` を残して push する。`master` への push だけではサイトは更新されない。

GitHub Actions からの公開に切り替える場合は、リポジトリの **Settings → Pages → Source** で **GitHub Actions** を選択し、**Actions → Stsbot Pages → Run workflow** で `master` を指定する。[公開ワークフロー](.github/workflows/pages.yml)は手動実行時に再現と採点を検証し、成功した場合に `runs/advisor-site/` だけを配信する。

## 定石の候補を探す

[初手の比較実験](experiments/ironclad/README.md)では、Act 1 で敵が 1 体、被弾予告がなく、未強化の強打とストライクが両方使える場面を調べた。追加の 200 シードのうち条件に合った 174 件で、強打を先に出したほうが戦闘終了 HP は平均 0.75 高かった。被弾予告がある場合は明確な差が出なかった。

```sh
# 前半 50 ランから候補を探し、後半 50 ランで初手を入れ替えて比較する
uv run --locked python -m stsbot.a20 discover experiments/ironclad/records.jsonl \
    --model models/a20/transfer.npz --include-starters

# 未使用のインデックス 100〜299 で特定のカードの組み合わせを調べる
uv run --locked python -m stsbot.a20 confirm Bash Strike_R --act 1 --start 100 --episodes 200
```

CI でも毎回、初期カードを除いて候補を抽出する。比較結果はサマリーと成果物 `a20h-transfer-100` の `strategy/` に保存する。

## アイアンクラッドの小型モデルとの比較

`bash scripts/benchmark-a20.sh` で、教師の Apotheosis `pi3c10` から学習した 2 つの自作モデルを同じ 100 ランで比較する。どちらも教師を呼び出さずに動き、戦闘では 2 枚までの撃破手順を確認する。評価シードは 2026、インデックスは 0〜99。

| 学習段階 | 平均到達階 | 最高階 | Act 2 到達 | Act 3 到達 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 模倣学習 | 12.28 | 30 | 10/100 | 0/100 | 0/100 |
| 模倣学習 ＋ PPO | 17.05 | 33 | 30/100 | 0/100 | 0/100 |

PPO 追加学習後の到達階は、模倣学習直後と比べて 71 ランで上がり、11 ランで変わらず、18 ランで下がった。小型モデルの心臓撃破は未達成。追加学習後も 52 ランが 16 階で終了した。

CI は `master` への push とプルリクエストごとにこの比較を行う。結果は GitHub Actions のサマリーと成果物 `a20h-100` で確認できる。ローカルの集計は `runs/ci-a20/results.txt`、各ランは `runs/ci-a20/runs.csv` に保存される。

教師の対戦収集からやり直すには `bash scripts/train-a20.sh` を実行する。[学習方法、報酬、評価条件](docs/a20-ja.md)に各段階のコマンドと設定をまとめた。

## A0 の単独戦闘を試す

こちらは初期デッキ、アセンション 0、HP 80 で Cultist または Jaw Worm と戦う実験。方策は PPO でゼロから学習する。
標準のキャッシュ先が書き込み禁止のクラウドでは、先に `export UV_CACHE_DIR=/workspace/scratch/sts-uv-cache` を実行する。

```sh
uv sync --locked
uv run --locked python -m stsbot train --reward hp --output runs/hp.pt
uv run --locked python -m stsbot play runs/hp.pt --seed 2026 --start 0
```

`play` では、敵の予告ダメージ、現在のブロック、手札、選択した行動を判断ごとに表示する。`hand=[3, 1, 1]` はストライク 3 枚、防御 1 枚、強打 1 枚。最後の `hp` は戦闘後の回復を含む。`--start` で評価セット内の別の戦闘を指定できる。

### 今のターンで倒せるときの補正

`play` は標準で PPO と簡単なルールを組み合わせる。敵の HP とブロック、手札、残りエナジーから、ストライクの連打、強打、強打後のストライクで倒せるかを毎手確認する。強打後の弱体はすでに弱体中なら二重に計算しない。倒し切れなければ PPO の選択を使う。推論時だけの補正なので、以前のモデルでも再学習は不要。

```sh
# 同じ 1 戦を補正あり・なしで再生。補正が入ると元の行動も表示される
uv run --locked python -m stsbot play runs/hp.pt --seed 3331 --start 6
uv run --locked python -m stsbot play runs/hp.pt --seed 3331 --start 6 --ppo-only
```

HP 報酬で学習した 3 モデル（学習シード 42、43、44）を同じ 10,000 戦ずつで比較した（評価シード 8723）。PPO 単体と補正ありの両方が全勝し、平均終了 HP は 78.28 から 78.69 に増えた。モデルと対戦条件をそろえた 30,000 組中、改善 2,395 組、悪化 0 組。対象は冒頭の 2 種類の敵に限る。

### 学習と評価

```sh
# 勝利だけを報酬にして比較用モデルを作る
uv run --locked python -m stsbot train --reward win --output runs/win.pt

# 同じ対戦条件でランダム、ルールベース、各モデルの PPO 単体と補正あり（+hybrid）を評価する
uv run --locked python -m stsbot eval runs/hp.pt runs/win.pt --episodes 1000 --csv runs/eval.csv

# 短い動作確認とテスト
uv run --locked python -m stsbot train --updates 2 --envs 8 --horizon 32 --output runs/smoke.pt
uv run --locked pytest -q
```

- `train` は進捗を CSV 形式で標準出力に書く。`decisions` は累計判断数、`finished`、`wins`、`mean_hp` はその更新中に終了した戦闘の集計。既定の学習量は 128 並列 × 32 手 × 128 更新で 524,288 手。出力先の既存ファイルは上書きされる。学習済み重みと設定を保存し、`runs/` は Git の対象外。
- `eval` のモデル指定を省くと比較用の 2 方式だけを実行する。ランダムは重複カードを別々に数えて合法手から一様に選ぶ。ルールベースは一撃で倒せる攻撃を優先し、未防御のダメージが 5 以上なら防御し、弱体を付与してから攻撃する。
- 学習中は行動を確率的に選ぶ。評価中の PPO は合法手のうち最も確率の高い行動を選ぶ。評価の乱数シードはエンジンの `eval_seeds` で生成し、学習用と分離する。`eval` の CSV にある `seed` と `index` が `play` の `--seed` と `--start` に対応する。

### 100 戦の勝率を比較する

リポジトリのルートで `bash scripts/benchmark.sh` を実行すると、学習シード 42 で HP 報酬のモデルを作り、同じ 100 戦（評価シード 2026、インデックス 0〜99）を各方式でプレイする。勝率は各方式の勝利数を 100 で割った値。敵別の行ではその敵との対戦数を分母にする。

`runs/ci/` に学習済みモデル（`hp.pt`）、学習ログ（`train.csv`）、各対戦の結果（`fights.csv`）、集計（`results.txt`）が出力される。普段の学習で使う `runs/hp.pt` は変更しない。

### HP を報酬に含める効果

以下は補正を無効にしたときの測定値。評価シードの基準値は 2026、インデックスは 0〜9,999。各方式で同じ 10,000 戦（Cultist 4,915 戦、Jaw Worm 5,085 戦）を評価した。PPO は学習シード 42、43、44 の 3 モデルの平均。死亡時の HP は 0 として集計した。

| 方式 | 勝率 | 平均終了 HP / 80 | 平均判断数 |
| --- | ---: | ---: | ---: |
| ランダム | 81.12% | 38.17 | 17.88 |
| ルールベース | 100% | 77.79 | 11.66 |
| PPO・勝利のみ | 100% | 76.41 | 12.00 |
| PPO・勝利と HP 増減 | 100% | **78.22** | **9.97** |

勝率が同じ条件でも、HP を報酬に加えると平均で 1.81 HP 多く残った。学習シード順の平均終了 HP は勝利のみで 74.78、77.43、77.02、HP 込みで 78.29、78.26、78.11。この結果が他の敵や連戦にも当てはまるかは未検証。

<details>
<summary>表を再現するコマンド（Bash）</summary>

```bash
mkdir -p runs/experiments
for seed in 42 43 44; do
  for reward in hp win; do
    path="runs/experiments/$reward-$seed"
    uv run --locked python -m stsbot train --seed "$seed" --reward "$reward" --output "$path.pt" > "$path.csv"
  done
done
uv run --locked python -m stsbot eval runs/experiments/{hp,win}-{42,43,44}.pt \
  --episodes 10000 --seed 2026 --csv runs/experiments/eval.csv
```

</details>

### 仕組み

- [戦闘環境](stsbot/combat.py) では HP、ブロック、エネルギー、手札と山札のカード別枚数、敵の予告・状態効果などを読み取る。シードや山札の順序はモデルに渡さない。エンジンの合法手を「ターン終了・ストライク・防御・強打」にまとめ、選べない行動の確率を 0 にする。
- [PPO](stsbot/ppo.py) は方策と価値をそれぞれ隠れ層が 2 層のニューラルネットで学習する。`hp` の各手の報酬は `3 × 戦闘勝利 + (回復 HP − 損失 HP) / 80`、`win` は勝利の項のみ。割引率 1、GAE の λ は 0.95。勝利加点は勝利時の 1 回だけ。単独戦闘では階が変わらないため、階層報酬は使わない。
- [評価処理](stsbot/evaluate.py) は並列スロットごとに指定された最初の戦闘だけを集計する。戦闘終了時の HP は `ep_stats`、HP 増減は `events` を使う。自動リセット後の HP が報酬に混ざるのを防ぎ、エンジンエラーや途中打ち切りは実験を停止して知らせる。
