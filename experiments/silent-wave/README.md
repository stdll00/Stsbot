# サイレント A0　同じ局面で勝敗を変えた判断を調べる

**[A0 の前回候補](../silent-a0/README.md)に比べ、第3幕突破が33.06%から39.11%に増えた。** 先読みなしの新しいシード2,048個で、幽霊議会を断り、通常戦で一部のポーションを温存した。心臓撃破は49回から58回で、増加が再現するかはまだ不確か。

## 新しい方策を試す

```sh
python -m scripts.silent_ascent wave --game 2X35EV6090LZK --device cpu
python -m scripts.silent_ascent_eval wave_spear --game 2X35EV6090LZK
```

1行目は先読みなし。2行目はブラウザと同じ先読みに第2幕ボスと盾・矛の探索、第4幕の心臓用の評価を加える。例のシードは心臓撃破例として選んだもの。勝率は下の全件比較を参照。プロファイル省略時の挙動と公開サイト、A20Hの設定は維持した。

## 勝敗の変化を分けて調べる

開発に使ったシード群761992・761993で、まず[幽霊議会](https://wikiwiki.jp/slaythespire/幽霊議会)まで同じ手順を再生し、幻姿を取らずに最大HPを維持した。その後は同じ方策でランを最後まで進めた。ポーション温存は複数の条件を比較した。開発用1,024ランでは、元の352回の第3幕突破が、幽霊議会だけで387回、温存だけで363回、両方で405回になった。ここで条件を固定して次の2群で検証した。

- [イベント](../../stsbot/a20/silent_route.py)では幽霊議会を断る。他のイベント、デッキ編集、カード取得、鍵の制約は引き継ぐ。
- [ポーション](../../stsbot/a20/silent_potions.py)は17～49階の通常戦で「HP＋ブロック−最大予告ダメージ」が20以上の場合に限定。元の方策が温存対象を使おうとした時だけ、そのポーションを含む温存対象の全ターゲットを候補から除き、残りの合法手を同じモデルで再評価する。ドーム所持、観測の欠落、代わりの合法手がない場合は元の判断を残す。

| 先読みなし | 第2幕到達 | 第3幕到達 | 50階到達 | 第3幕突破 | 心臓到達 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 681300・1,024ラン | 917 → 917 | 622 → 682 | 549 → 603 | 333 → 388 | 253 → 297 | 27 → 32 |
| 681301・1,024ラン | 911 → 911 | 636 → 687 | 548 → 610 | 344 → 413 | 259 → 313 | 22 → 26 |
| 計2,048ラン | 1,828 → 1,828 | 1,258 → 1,369 | 1,097 → 1,213 | 677 → 801 | 512 → 610 | 49 → 58 |

左が `a0`、右が `wave`。各群の `eval_seed(群番号, i)` を i=0 から順に使った。ネオーから鍵を集め、第4幕到達または第3幕での勝利を第3幕突破とする。すべての開始を分母に含める。新たに突破したのは230ラン、逆に失ったのは106ラン（両側正確 McNemar 検定で p=1.14×10⁻¹¹）。心臓撃破は27増・18減（p=0.233）。突破率の95% Wilson下限は37.02%で、次の難度に進む基準の50%に届かない。

[集計と再生検証](fast.json)には全行動の合法性、終局、介入時の観測による条件の確認を含めた。温存時は元の選択が対象であること、代替手が制限後に合法であることを調べる。モデルのスコアの再計算は通し評価で行う。

```sh
python -m scripts.silent_wave_report --seeds 681300 681301 --verify
for seed in 681300 681301; do
  python -m scripts.silent_ascent a0 wave --evaluate --games 1024 --seed "$seed" --device cpu --output runs/silent-wave
done
python -m scripts.silent_wave_report --root runs/silent-wave --seeds 681300 681301 --verify
```

## 先読み付きでも差が残るか

[前回の先読み付き方策](../silent-a0/README.md)と同じ2群で比較した。先読み、鍵の制約、対戦相手の設定を両方でそろえた。両群とも前回の評価に使ったことがあるため、新規の先読みなし2,048ランとは分けて集計した。

| 各256ラン、左が `a0_spear`、右が `wave_spear` | 第3幕到達 | 50階到達 | 第3幕突破 | 心臓到達 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 681205 | 157 → 181 | 144 → 157 | 106 → 119 | 92 → 101 | 9 → 13 |
| 761994 | 172 → 175 | 154 → 156 | 109 → 115 | 91 → 96 | 10 → 7 |
| 計512ラン | 329 → 356 | 298 → 313 | 215 → 234 | 183 → 197 | 19 → 20 |

[全件再生と集計](search.json)では、第3幕突破は45増・26減（41.99% → 45.70%、両側正確 McNemar 検定 p=0.0319）。心臓撃破は6増・5減で、2群目では減った。第3幕突破率の95% Wilson下限は41.44%。

```sh
python -m scripts.silent_wave_report --seeds 681205 761994 --episodes 256 --search --control-root experiments/silent-a0 --verify
for seed in 681205 761994; do
  python -m scripts.silent_ascent_eval wave_spear --episodes 256 --seed "$seed" --output runs/silent-wave
done
```

## どの選択で勝敗が変わったか

[同じ提示からの分岐と学習結果](offers/README.md)には、レリック、ボスのカード報酬、イベントごとに、元の手を変えて勝ちに転じた回数と失った回数を記録した。ボスレリックの提示1,537回で3択すべてを比較し、ラン単位の交差検証で第3幕突破は70回増・52回減。ボスのカード報酬では24回増・27回減だった。

[まきびし](https://wikiwiki.jp/slaythespire/まきびし)の多段攻撃への効果も調べた。学習用の `a0` が[心臓に着いた272戦](cards-55.jsonl.gz)で、戦闘直前に1枚加えると追加なしの19勝から33勝に増えた（22増・8減）。残像も33勝（25増・11減）。一方、道中の報酬と店でまきびしを優先した別の学習用1,024ランでは第3幕突破が410回から401回に減った。道中で一律に優先する案は見送った。

```sh
python -m scripts.silent_battles cards --floor 55 --profile a0 --seeds 681284 --source experiments/silent-wave/offers --batch 192 --output runs/silent-wave/cards-55.jsonl.gz
```

## ボス戦の改善がラン全体に与える効果

[以前の先読み](../silent-plans/README.md)を増やした2つの実験では、第3幕突破率に明瞭な上積みがなかった。ボス1戦の勝敗を学習に使い、方策の採否はネオーからの勝率で判断する。

## 同じ戦闘の直前でカードを1枚変える

サイレントの[毒と防御の組み合わせ](https://wikiwiki.jp/slaythespire/サイレント)と、[タイムイーター戦の手数制限](https://wikiwiki.jp/slaythespire/タイムイーター)を参考に、長期戦で価値が変わりそうな8枚を調べた。

学習用の `rest_draft_craft` がボスに到達した各ランについて、戦闘直前のマップ選択を複製した。デッキを維持する条件と、カードを1枚追加する8条件で、共通の仮想乱数を使って戦闘終了まで同じモデルでプレイした。第2幕は `train_seed(681280, i, 0)`、第3幕はこれに681281を追加。各群 i = 0〜1023。実際の報酬に出なかったカードも仮に追加する訓練用の比較で、製品版のランにカードを追加する処理はない。

| 追加カード | [第2幕ボス 889戦](cards-33.jsonl.gz) | [第3幕ボス 1,009戦](cards-50.jsonl.gz) |
| --- | ---: | ---: |
| 追加なし | 612 | 499 |
| 残像 | 684（+132 / −60） | 616（+181 / −64） |
| 有毒ガス | 681（+137 / −68） | 527（+128 / −100） |
| フットワーク | 643（+117 / −86） | 543（+132 / −88） |
| 不快感 | 631（+110 / −91） | 604（+184 / −79） |
| 脚払い | 628（+96 / −80） | 577（+158 / −80） |
| 死霊化 | 643（+117 / −86） | 525（+126 / −100） |
| まきびし | 622（+97 / −87） | 491（+112 / −120） |
| 剣の舞 | 602（+83 / −93） | 488（+105 / −116） |

括弧内は追加なしから勝ちに変わった戦数と負けに変わった戦数。有毒ガスを持っていなかった第2幕の400戦に限ると79勝を取り戻し29勝を失った。追加によるデッキ枚数・ドロー順の変化も含む。同じカードを序盤で取るときの価値や、他の候補を見送る費用はこの比較から推定できない。1局面につき仮想乱数は1通りで、8条件を探索的に比較している。

## 先読みの予算

いずれも対照はネオーから鍵を集める `rest_draft_craft`。第3幕突破は第4幕到達または第3幕での勝利で、途中敗退とターン上限も分母に含めた。初回の変更点までの対照の記録を再利用し、以降の行動と勝敗を再計算した。全件をネオーから再生し、合法手、終局、介入記録を確認した。

| 変更 | シード群 | 第3幕到達 | 第3幕突破 | 新たに突破 / 逆に未達 | 心臓撃破 |
| --- | --- | ---: | ---: | ---: | ---: |
| 大技対策を12標本に増加 | [681236・1,024戦](twelve/compare-681236.json) | 640 → 646 | 240 → 240 | +9 / −9 | 8 → 8 |
| 同上 | [681261・512戦](twelve/compare-681261.json) | 308 → 309 | 133 → 134 | +7 / −6 | 4 → 4 |
| 第2幕ボスで毎ターン再検討 | [681261・512戦](turns/replan33.json) | 308 → 347 | 133 → 127 | +18 / −24 | 4 → 4 |
| 第3幕ボスで毎ターン再検討 | [681261・512戦](turns/replan50.json) | 308 → 308 | 133 → 130 | +27 / −30 | 4 → 2 |

- [12標本の閾値](twelve/policy.json)は681235で決めた。オートマトンとチャンプは仮想1勝差で変更し、タイムイーターでは変更を見送った。既存の3標本の実験で使った2群に再適用した結果は373 → 374 / 1,536。新規のシード群による確証ではない。
- 毎ターン再検討する条件では、そのターンに初めて複数の手が選べるときに、各合法手から共通の仮想3標本で3ターン先まで進めた。次ターンでは実際に見える手札で再計算する。第2幕ボス戦では52勝を取り戻し13勝を失ったが、第3幕突破にはつながらなかった。第2幕・第3幕は単独比較であり、同じ開始を重複集計しない。
- いずれも本番の山札順や将来の勝敗は参照しない。訓練中に実際の行動の寄与を測る別の実験では、訓練ランの同じ状態から1手だけ変更して、以後は元の戦闘方策で最後まで進める。学習用シード以外を渡すと停止する。

## 再現

リポジトリ直下から実行する。実験ではCPU、PyTorch 1スレッドを使用した。実行環境やバッチサイズで、数値がほぼ同じ手の順序が変わる場合がある。

```sh
out=runs/silent-wave
src=experiments/silent-plans
for s in 681280 681281; do
  python -m scripts.silent_ascent rest_draft_craft --device cpu --seed "$s" --games 1024 --output "$out"
done
python -m scripts.silent_battles cards --floor 33 --seeds 681280 --source "$out" --output "$out/cards-33.jsonl.gz"
python -m scripts.silent_battles cards --floor 50 --seeds 681280 681281 --source "$out" --output "$out/cards-50.jsonl.gz"
python -m scripts.silent_plans fit --seed 681235 --trials 12 --output "$out/twelve"
python -m scripts.silent_plans test --seed 681236 --trials 12 --output "$out/twelve"
python -m scripts.silent_plans test --seed 681261 --games 512 --source "$src" --trials 12 --output "$out/twelve"
for f in 33 50; do
  python -m scripts.silent_summit "$src/fast-rest_draft_craft-a0-681261-512.jsonl.gz" "$out/replan$f-681261.jsonl.gz" --floor "$f" --profile rest_draft_craft --device cpu --trials 3 --turns 3 --batch 56 --plan turns
done
```

同梱の通し評価を検証するには次を実行する。

```sh
out=experiments/silent-wave
base=experiments/silent-plans/fast-rest_draft_craft-a0-681261-512.jsonl.gz
python -m scripts.silent_summit_report experiments/silent-summit/fast-rest_draft_craft-a0-681236-1024.jsonl.gz "$out/twelve/plans-681236.jsonl.gz" --seed 681236 --verify
python -m scripts.silent_summit_report "$base" "$out/twelve/plans-681261.jsonl.gz" --seed 681261 --verify
for f in 33 50; do
  python -m scripts.silent_summit_report "$base" "$out/turns/replan$f-681261.jsonl.gz" --seed 681261 --fork "$f"
done
```
