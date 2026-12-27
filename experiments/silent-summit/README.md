# サイレント A0 のショップとデッキ編集

**第3幕突破率は前回候補の19.4%から26.1%に上がった。** 同じ1,024シードで139戦が新たに突破し、71戦が逆に突破を逃した。差は +6.64 ポイント（対応のある差の近似95%信頼区間 +3.90〜+9.39、両側正確 McNemar 検定 p=0.00000313）。第1幕の脱落は増えた。心臓撃破の改善は確認できない。

[前回の実験](../silent-credit/ascent.md)の先読みなしの候補 `rest_draft` を対照とした。両群ともネオーから開始し、A0 で鍵を集めて心臓を目指す。第3幕突破は第4幕への進出または第3幕での勝利であり、途中敗退やターン上限も分母に含めた。公開版 v1.17 の重みとブラウザの既定動作は維持した。

## 別の1,024シードでの比較

予備実験で選んだ `craft` だけを加えた。対照も候補も PyTorch で実行し、ボスの先読みは使っていない。比較には `eval_seed(681235, i)` の i=0〜1023 を使った。差の区間は各シードの突破指標の差（−1、0、+1）の平均 ± 1.96 × 標本標準偏差 / √1024 で求めた。

| 到達点 | rest_draft | rest_draft_craft | 新たに達成 | 逆に未達 |
| --- | ---: | ---: | ---: | ---: |
| 第2幕 | 974 | 956 | 5 | 23 |
| 第3幕 | 579 | 645 | 153 | 87 |
| 50階 | 469 | 548 | 168 | 89 |
| 第3幕突破 | 199 | 267 | 139 | 71 |
| 心臓到達 | 124 | 183 | 110 | 51 |
| 心臓撃破 | 7 | 9 | 8 | 6 |

[全2,048件を再生した検証結果](craft.json)で、両群とも違法手と未完了のランはゼロ。主指標は第3幕突破。ほかの到達点は探索的に扱う。心臓撃破は p=0.79。前回の基準は異なる256シード以上で第3幕突破率の95% Wilson 信頼区間の下限が50%超。候補の下限は23.5%なので A0 を継続する。

50階到達後の内訳は、タイムイーターが31/139 → 57/159、目覚めし者が78/151 → 95/175、ドヌーとデカが90/179 → 115/214。到達したデッキや残りHPも変わるため、戦闘中の判断だけの差は推定できない。候補でもタイムイーター戦の勝率は35.8%にとどまった。

## 変更した判断

- ショップでは危険な呪いの除去や、デッキに合うカードの購入を優先する。例えば毒を入れていれば Catalyst を買い、すでに持っている補助カードを重複購入しにくくした。
- 削除や変化では強力なカードを残し、未強化の基本カードを優先する。複製では呪いや基本カードを避け、強化では Apotheosis や Footwork などを優先する。
- 新しい規則は50階以降と観測が欠けた局面には介入しない。手札・山札の将来の順序やシード番号を判断材料にしていない。

## 予備実験

前回の `train_seed(681211, i, 0)` の256戦を再利用した。予備比較には候補の選択による偏りがある。

| 案 | 50階 | 第3幕突破 | 心臓撃破 |
| --- | ---: | ---: | ---: |
| 前回の rest_draft | 107 | 49 | 2 |
| 毒・長期戦を重視する rest_scaling | 107 | 51 | 2 |
| ショップ・デッキ編集を変える rest_draft_craft | 115 | 59 | 2 |
| 両方を変える rest_scaling_craft | 118 | 54 | 2 |
| 50階でタイムイーターと目覚めし者に個別対応 | 107 | 49 | 1 |
| 33階で2ターン先読み | 110 | 48 | 2 |
| 50階で2ターン先読み | 107 | 45 | 2 |

## ボス戦での勝敗への寄与

前回の `rest_draft` の履歴をボス到達時点まで再生した。到達前の行動や未到達のランはそのまま使った。個別ルールはタイムイーターが12枚目でターンを終えるときのカード選択と、目覚めし者戦での取り巻きへの攻撃を調整した。

先読みは各合法手を同じ2つの仮想状態で評価する。シミュレータが公開情報と矛盾しないよう山札などを再サンプルし、2ターン先の価値を既存モデルで推定する。第2幕には専用の戦闘評価器、第3幕には終盤の評価器を使う。実際の山札順や、記録した勝敗を手の選択に使わない。

[50階の行動別の結果](boss50-credit.json.gz)では101戦で1,303手を変更した。各戦闘の最初の k 回の変更まで採用し、残りを元の方策に戻して第3幕突破の成否を測る。記録の `wins[k]` がその結果で、`steps[k]` の寄与は `wins[k+1] - wins[k]`。同じ戦闘の中でも80回は敗北から勝利に、84回は勝利から敗北に変わった。戦闘単位では8勝を得て12勝を失った。効果は採用順と後続の方策に依存する。個々の手を独立な標本とはみなさない。

変更を採用する上限を0、1、2、4、8、16、32、無制限から選んだ。[予備データでの選択](limit.json)は0回だった。無制限の探索を既定動作に組み込む根拠は得られなかった。

## 試す方法

リポジトリのルートから実行する。単発のシードはブラウザと同じ表記。先読みを試す場合は `--boss-search 33` や `--boss-search 50` を付ける。50階の変更回数は `--change-limit` でも制限できる。

```sh
python -m scripts.silent_ascent rest_draft_craft --game 2B
python -m scripts.silent_ascent --seed 681211 --games 256 --output runs/summit/screen rest_scaling rest_draft_craft rest_scaling_craft
python -m scripts.silent_ascent --evaluate --seed 681235 --games 1024 --output runs/summit rest_draft rest_draft_craft
python -m scripts.silent_summit_report runs/summit/fast-rest_draft-a0-681235-1024.jsonl.gz runs/summit/fast-rest_draft_craft-a0-681235-1024.jsonl.gz --seed 681235 --verify
python -m scripts.silent_craft_credit runs/summit/fast-rest_draft-a0-681235-1024.jsonl.gz runs/summit/fast-rest_draft_craft-a0-681235-1024.jsonl.gz runs/summit/craft-credit.json.gz --seed 681235
```

`--verify` は保存済みの行動をエンジンで再生し、合法手、シード、終局、記録された置換と最終戦績を確認する。CPU と GPU の演算差で僅差の行動が変わる可能性がある。以下はボス戦の分岐と検証の例。

```sh
python -m scripts.silent_summit experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss50.jsonl.gz
python -m scripts.silent_summit_report experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss50.jsonl.gz --screen --seed 681211 --fork 50
python -m scripts.silent_summit_credit experiments/silent-credit/screen/rest_draft-681211-256.jsonl.gz runs/summit/boss50.jsonl.gz runs/summit/boss50-credit.json.gz --fit 681211 --policy runs/summit/limit.json
```
