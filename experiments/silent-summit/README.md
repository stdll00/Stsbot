# サイレント A0 のショップとデッキ編集

**サイレント A0 で第3幕突破が618/3,072（20.1%）から761/3,072（24.8%）に増えた。** ショップとデッキ編集の判断を変えると、365戦が新たに突破し、222戦が逆に突破を逃した。心臓到達は390戦から512戦に増えた。心臓撃破は22戦から26戦で、差を判断するには少ない（p=0.56）。

[前回の実験](../silent-credit/ascent.md)の先読みなしの候補 `rest_draft` を対照とした。両群ともネオーから開始し、A0 で鍵を集めて心臓を目指す。第3幕突破は第4幕への進出または第3幕での勝利であり、途中敗退やターン上限も分母に含めた。公開版 v1.17 の重みとブラウザの既定動作は維持した。

ブラウザ版の探索を併用した参考実験では、以前から使っている512シードで158戦（30.9%）を突破した。デッキ編集前の同じ探索設定では124戦だった。詳細は[ブラウザ版の比較](#ブラウザ版の探索を含めた比較)を参照。

## 前回の候補と同じシードでの比較

| シード群 | 前回候補 | 今回の候補 | 新たに突破 | 逆に未達 | 差 | 両側 p 値 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [681235](craft.json) | 199/1,024 | 267/1,024 | 139 | 71 | +6.64 ポイント | 0.00000313 |
| [681236](replicate.json) | 215/1,024 | 240/1,024 | 100 | 75 | +2.44 ポイント | 0.0693 |
| [681237](holdout.json) | 204/1,024 | 254/1,024 | 126 | 76 | +4.88 ポイント | 0.000533 |
| [合計](pooled.json) | 618/3,072 | 761/3,072 | 365 | 222 | +4.65 ポイント | 3.88 × 10⁻⁹ |

第1群の結果を見てから第2群でも同一シードの対照を追加した。さらに方策を固定して未使用の第3群で再検証した。全群で差の向きは同じだったが、第2群単独では5%水準で有意な差と判定できない。合計の近似95%信頼区間は +3.12〜+6.19 ポイント。p 値は対応のある両側正確 McNemar 検定。探索的な合計は効果の大きさを把握するためのもの。全体の第2幕到達は2,904戦から2,892戦になった。第1群の序盤の悪化は第2群では再現しなかった。

## 第1群の詳細

予備実験で選んだ `craft` だけを加えた。対照も候補も PyTorch で実行し、ボスの先読みは使っていない。比較には `eval_seed(681235, i)` の i=0〜1023 を使った。差の区間は各シードの突破指標の差（−1、0、+1）の平均 ± 1.96 × 標本標準偏差 / √比較組数 で求めた。

| 到達点 | rest_draft | rest_draft_craft | 新たに達成 | 逆に未達 |
| --- | ---: | ---: | ---: | ---: |
| 第2幕 | 974 | 956 | 5 | 23 |
| 第3幕 | 579 | 645 | 153 | 87 |
| 50階 | 469 | 548 | 168 | 89 |
| 第3幕突破 | 199 | 267 | 139 | 71 |
| 心臓到達 | 124 | 183 | 110 | 51 |
| 心臓撃破 | 7 | 9 | 8 | 6 |

[全2,048件を再生した検証結果](craft.json)で、両群とも違法手と未完了のランはゼロ。主指標は第3幕突破。ほかの到達点は探索的に扱う。心臓撃破は p=0.79。前回の基準は異なる256シード以上で第3幕突破率の95% Wilson 信頼区間の下限が50%超。第1群での下限は23.5%、合計の下限は23.3%なので A0 を継続する。

50階到達後の内訳は、タイムイーターが31/139 → 57/159、目覚めし者が78/151 → 95/175、ドヌーとデカが90/179 → 115/214。到達したデッキや残りHPも変わるため、戦闘中の判断だけの差は推定できない。候補でもタイムイーター戦の勝率は35.8%にとどまった。

## 変更した判断

- ショップでは危険な呪いの除去や、デッキに合うカードの購入を優先する。例えば毒を入れていれば Catalyst を買い、すでに持っている補助カードを重複購入しにくくした。
- 削除や変化では強力なカードを残し、未強化の基本カードを優先する。複製では有力な候補があれば呪いや基本カードより優先し、強化では Apotheosis や Footwork などを優先する。
- 新しい規則は50階以降と観測が欠けた局面には介入しない。手札・山札の将来の順序やシード番号を判断材料にしていない。

## 予備実験

前回の `train_seed(681211, i, 0)` の256戦を再利用した。[予備比較の検証結果](pilot.json)には候補の選択による偏りがある。

| 案 | 50階 | 第3幕突破 | 心臓撃破 |
| --- | ---: | ---: | ---: |
| 前回の rest_draft | 107 | 49 | 2 |
| 毒・長期戦を重視する rest_scaling | 107 | 51 | 2 |
| ショップ・デッキ編集を変える rest_draft_craft | 115 | 59 | 2 |
| 両方を変える rest_scaling_craft | 118 | 54 | 2 |
| 50階でタイムイーターと目覚めし者に個別対応 | 107 | 49 | 1 |
| 33階で2ターン先読み | 110 | 48 | 2 |
| 50階で2ターン先読み | 107 | 45 | 2 |

## 同じ局面から変更を一つずつ増やした結果

[行動ごとの記録](craft-credit.json.gz)では1,024組のうち886組で行動が変わり、ショップとデッキ編集で合計2,430回介入した。最初の k 回だけ介入し、その後を `rest_draft` に戻して終局まで進めた。k を一つ増やす前後では、その行動の直前までの履歴が同じになる。

| 変更した判断 | 変更回数 | 第2幕到達の純増 | 第3幕到達の純増 | 第3幕突破に転じた回数 | 突破を失った回数 | 突破の純増 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 購入するカード | 812 | −9 | +17 | 97 | 65 | +32 |
| 削除するカード | 273 | −4 | +34 | 39 | 18 | +21 |
| 強化するカード | 628 | −1 | +12 | 47 | 39 | +8 |
| 変化させるカード | 79 | −1 | +10 | 8 | 4 | +4 |
| ショップで削除に支払うか | 636 | −3 | −7 | 55 | 53 | +2 |
| 複製するカード | 2 | 0 | 0 | 1 | 0 | +1 |
| 合計 | 2,430 | −18 | +66 | 247 | 179 | +68 |

例えば index 294 の3階では、ポーションの購入を Noxious Fumes の購入に替えると第3幕を突破できた。このランで変更したのはこの1手だけだった。削除対象の変更では273件のうち270件でストライクを選んだ。削除にお金を使う判断と、削除画面でどのカードを選ぶかは別に数えた。

`steps` は判断番号、階、種類、変更前、変更後の順。`outcomes[k]` は k 回変更した場合の第2幕到達、第3幕到達、第3幕突破を表す。複数回勝敗が変わるランがあり、247と179は手単位の逆転数。ラン単位の139と71とは分母が異なる。どちらも差は68となる。寄与は適用順と後続の方策によって変わるので、全局面でそのカードが有利とは言えない。

## ボス戦での勝敗への寄与

前回の `rest_draft` の履歴をボス到達時点まで再生した。33階のボスで先読みすると第3幕到達は138戦から147戦になったが、突破は49戦から48戦になった。到達前の行動や未到達のランはそのまま使った。個別ルールはタイムイーターが12枚目でターンを終えるときのカード選択と、目覚めし者戦での取り巻きへの攻撃を調整した。

先読みは各合法手を同じ2つの仮想状態で評価する。シミュレータが公開情報と矛盾しないよう山札などを再サンプルし、2ターン先の価値を既存モデルで推定する。第2幕には専用の戦闘評価器、第3幕には終盤の評価器を使う。実際の山札順や、記録した勝敗を手の選択に使わない。

[50階の行動別の結果](boss50-credit.json.gz)では101戦で1,303手を変更した。各戦闘の最初の k 回の変更まで採用し、残りを元の方策に戻して第3幕突破の成否を測る。記録の `wins[k]` がその結果で、`steps[k]` の寄与は `wins[k+1] - wins[k]`。途中の変更を合計すると80回は敗北から勝利に、84回は勝利から敗北に変わった。戦闘単位では8勝を得て12勝を失った。効果は採用順と後続の方策に依存する。個々の手を独立な標本とはみなさない。`by_move` は変更後のカード名などで集計する。同じカードで対象だけを変える例もある。元の行動IDは `boss50.jsonl.gz` の `index` と判断番号から照合できる。

変更を採用する上限を0、1、2、4、8、16、32、無制限から選んだ。[予備データでの選択](limit.json)は0回だった。無制限の探索を既定動作に組み込む根拠は得られなかった。

[第1群での追加比較](rollout.json)では、50階に到達した469戦で同じ開始状態から回数の制限を設けず各手で2ターン先読みすると第3幕突破が199戦から220戦に増えた（61戦改善・40戦悪化、p=0.046）。複数案の探索中に見つけた差であり、予備比較とは方向が異なる。[5,101手の変更](summit-credit.json.gz)を順に採用すると、途中の逆転が410回、逆方向が389回あった。タイムイーター戦が31/139から51/139に変化し、ほかの2組は合計168/330から169/330となった。

### タイムイーターだけに適用

第1群の結果から、50階のボスがタイムイーターのときだけ探索する案を選んだ。第2群ではデッキ編集案と同じ履歴をボス到達まで使い、ほかのボス戦では保存済みの行動を維持した。[タイムイーター限定の比較](time-paired.json)では178戦中の勝利が56戦から72戦に増え、第3幕突破は240戦から256戦に増えた（改善28・悪化12、p=0.0166）。心臓撃破は8戦から10戦となった。第2群の探索前の結果は選択時に判明していた。

さらに未使用の[第3群で同じ比較](holdout-paired.json)を行うと、タイムイーター戦は64/169から72/169になり、突破は254/1,024から262/1,024になった（23戦改善・15戦悪化、p=0.256）。心臓撃破は9戦から8戦に減った。探索による上積みの方向は同じだが、第3群単独では明確な差と判断できない。[前回の候補を含む比較](holdout.json)ではデッキ編集とタイムイーター限定探索を合わせて204戦から262戦に増えた（135戦改善・77戦悪化、p=0.0000824）。

具体例として、結果を見て選んだ第2群の index 274 はシード `47EMCM32W4KR9`。CPUで単発実行すると、探索なしで50階敗退、探索を入れるとタイムイーター戦で8手を変更して残りHP12で心臓を撃破した。単発実行と一括実行では同じ効果のカードの手札位置などが異なる場合がある。

## 第1幕の介入条件を学習

最初の1,024組の結果を確認した後、このデータを新しい候補 `rest_draft_fitted` の学習に使った。ショップで購入や削除を提案する種類ごとに、第2幕到達・第3幕到達・第3幕突破の純増を2、3、10の重みで合計した。50ラン以上に提案し、合計が負になったときだけ元の判断を採用する。重みと最低件数は、序盤の脱落も考慮しつつ最終突破を優先するために置いた実験条件である。

[学習した条件](early.json)は、第1幕で Footwork を買う提案と削除に支払う提案の2つ。元の方策がそれらを選んだ場合は禁止しない。第2幕以降は `rest_draft_craft` と同じ判断を使う。

選定用データとは重ならない `eval_seed(681236, i)` の1,024戦で、この制限を追加するかを[比較した](learned.json)。第3幕突破は240戦から227戦に減った（改善15・悪化28、p=0.066）。第2幕到達も973戦から967戦に減った。心臓撃破は8戦から9戦に変わった。第1幕の制限が有効という証拠は得られず、推薦は `rest_draft_craft` のままとした。

## ブラウザ版の探索を含めた比較

前回も使用した `eval_seed(681221, i)` の512戦で、公開版の探索に第2幕ボス探索を加えた設定を使った。過去の結果を知った上での追加実験なので参考値として扱う。[前回の経路案との比較](browser-paired.json)では、`climb-route` の82戦から `climb-rest_draft` の124戦に増えた（74戦改善・32戦悪化）。同じシードの公開版 v1.17 は52戦突破だった。ブラウザの探索方式は、上の50階に限定した2標本の実験とは異なる。

| 条件 | 第3幕到達 | 50階到達 | 第3幕突破 | 心臓到達 | 心臓撃破 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 公開版 v1.17 | 287 | 126 | 52 | 37 | 3 |
| 前回の climb-route | 335 | 257 | 82 | 47 | 1 |
| climb-rest_draft | 322 | 251 | 124 | 78 | 7 |
| climb-rest_draft_craft | 347 | 278 | 158 | 111 | 8 |

[デッキ編集のみを加えた比較](browser-gains.json)では24.2%から30.9%への変化で、69戦改善・35戦悪化（p=0.00111）。心臓撃破は7戦から8戦だった。第3幕突破率の95% Wilson下限は27.0%にとどまる。公開版と比較すると複数の判断が同時に変わる。デッキ編集を加えた場合の50階での勝利は、タイムイーターが47/91、ドヌーとデカが56/97、目覚めし者が55/90だった。

## 試す方法

リポジトリのルートから実行する。単発のシードはブラウザと同じ表記。先読みを試す場合は `--boss-search 33` や `--boss-search 50` を付ける。50階の変更回数は `--change-limit` でも制限できる。

```sh
python -m scripts.silent_ascent rest_draft_craft --game 2B
python -m scripts.silent_ascent --seed 681211 --games 256 --output runs/summit/screen rest_scaling rest_draft_craft rest_scaling_craft
python -m scripts.silent_ascent --evaluate --seed 681235 --games 1024 --output runs/summit rest_draft rest_draft_craft
python -m scripts.silent_ascent --evaluate --seed 681236 --games 1024 --output runs/summit rest_draft rest_draft_craft rest_draft_fitted
python -m scripts.silent_ascent --evaluate --seed 681237 --games 1024 --output runs/summit rest_draft rest_draft_craft
python -m scripts.silent_summit_report runs/summit/fast-rest_draft-a0-681235-1024.jsonl.gz runs/summit/fast-rest_draft_craft-a0-681235-1024.jsonl.gz --seed 681235 --verify
python -m scripts.silent_craft_credit runs/summit/fast-rest_draft-a0-681235-1024.jsonl.gz runs/summit/fast-rest_draft_craft-a0-681235-1024.jsonl.gz runs/summit/craft-credit.json.gz --seed 681235 --fit runs/summit/early.json
```

`rest_draft_fitted` はリポジトリ内の `early.json` を読む。`--fit` で別の場所に出力したファイルは自動採用しない。ブラウザ版と同じ探索を加えて単発で比較する場合は `python -m scripts.silent_ascent_eval rest_draft_craft --game 2B` を使う。

`--verify` は保存済みの行動をエンジンで再生し、合法手、シード、終局、記録された置換と最終戦績を確認する。CPU と GPU の演算差で僅差の行動が変わる可能性がある。以下はボス戦の分岐と検証の例。

```sh
python -m scripts.silent_summit experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss33.jsonl.gz --floor 33
python -m scripts.silent_summit experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/finisher.jsonl.gz --plan finisher
python -m scripts.silent_summit experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss50.jsonl.gz
python -m scripts.silent_summit_report experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss50.jsonl.gz --screen --seed 681211 --fork 50
python -m scripts.silent_summit_credit experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss50.jsonl.gz runs/summit/boss50-credit.json.gz --fit 681211 --policy runs/summit/limit.json
```

追加検証では前回の方策を50階から分岐させた。特定のボス戦に限定する例も示す。

```sh
python -m scripts.silent_summit runs/summit/fast-rest_draft-a0-681235-1024.jsonl.gz runs/summit/summit.jsonl.gz
python -m scripts.silent_summit_credit runs/summit/fast-rest_draft-a0-681235-1024.jsonl.gz runs/summit/summit.jsonl.gz runs/summit/summit-credit.json.gz --eval 681235 --policy runs/summit/limit.json
python -m scripts.silent_summit runs/summit/fast-rest_draft_craft-a0-681236-1024.jsonl.gz runs/summit/time.jsonl.gz --profile rest_draft_craft --time-eater --batch 600
python -m scripts.silent_summit runs/summit/fast-rest_draft_craft-a0-681237-1024.jsonl.gz runs/summit/time-holdout.jsonl.gz --profile rest_draft_craft --time-eater --batch 600
python -m scripts.silent_summit_report runs/summit/fast-rest_draft-a0-681237-1024.jsonl.gz runs/summit/fast-rest_draft_craft-a0-681237-1024.jsonl.gz runs/summit/time-holdout.jsonl.gz --seed 681237 --verify
python -m scripts.silent_ascent rest_draft_craft --game 47EMCM32W4KR9 --device cpu
python -m scripts.silent_ascent rest_draft_craft --game 47EMCM32W4KR9 --device cpu --boss-search 50 --time-eater
python -m scripts.silent_ascent_eval rest_draft --seed 681221 --episodes 512 --output runs/summit
python -m scripts.silent_ascent_eval rest_draft_craft --seed 681221 --episodes 512 --output runs/summit
```
