# A20H の改善案と判定

初期デッキを選別せず、ネオーからの**心臓撃破率**を上げるために、次にどの変更を試すかを整理した。[33d8075](https://github.com/stdll00/Stsbot/commit/33d8075) の保存記録を再集計したもので、公開モデルや既定の動作は変えていない。[開発方針](../strategy-ja.md)と[版ごとの実験記録](../model-versions-ja.md)も参照。

- **有望** は表に示した目的に効果が見込める。途中の到達数だけ増えた案は、撃破率への効果を別に確かめる。
- **見送り** はその条件での一律適用を避ける。失うランや計算量に見合う効果が見えたら再検討する。
- **保留** は勝敗が変わった件数が少ない、または未実施の仮説。各案に次の比較方法を記した。

| 対象 | 試す方法 | 判定 | 根拠 |
| --- | --- | --- | --- |
| ウォッチャー | [ボス連戦に絞って先読みする](watcher.md#ボス連戦に絞って先読みする) | 有望 | 55階到達が3組とも増加。心臓撃破は両版0件。 |

## 数字の読み方

同じキャラ・シードで比べ、矢印の左を比較元、右を変更後とした。「獲得」は右だけが達成、「喪失」は左だけが達成した件数。例えば20件から33件に増えても、元の20件をすべて維持できたとは限らない。

34階は第3幕入口、50・51階はボス連戦、55階は矛と盾、56階は心臓戦。到達は最終階がその階以上、撃破は勝敗フラグで判定する。途中からの再開、特定のレリックを引いたラン、敗戦から選んだ局面では対象を明記した。異なる版や再利用したシードの件数は足し合わせない。

以下はリポジトリ直下で実行できる集計例。比較する2版を `floors` と `hearts` に持つ記録に使える。既存の抽選を見てから決めた区分は探索用とし、変更を固定した後の確認には別のシードを使う。

```python
import gzip
import json

with gzip.open("experiments/double-boss/rows.jsonl.gz") as f:
    rows = [r for r in map(json.loads, f) if r["hero"] == "watcher"]
assert len(rows) == len({r["seed"] for r in rows}) == 6144
for goal in (51, 55, 56, "heart"):
    pairs = [r["hearts"] if goal == "heart" else [x >= goal for x in r["floors"]]
             for r in rows]
    old, new = zip(*pairs)
    gain = sum(b > a for a, b in pairs)
    loss = sum(a > b for a, b in pairs)
    print(goal, sum(old), sum(new), gain, loss)
```
