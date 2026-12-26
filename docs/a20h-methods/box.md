# パンドラの箱を開けた時点で方針を選ぶ試算

[判定に戻る](watcher.md#箱の中身でカード取得の方針を切り替える)

リポジトリ直下から `uv run --locked python` で実行する。シミュレーターで共通の3手を再生し、公開されたデッキから2種の有無を調べる。出力は種数ごとの件数と、各階に届いた件数（v1.15、切替案、v1.16 の順）、3案での到達フラグごとの内訳。[元の集計](../../scripts/check_box.py)と同様に57階を撃破と数える。

```python
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.check_box import moves
from scripts.seed_audit import read_rows
from stsbot.a20.environment import Runs
from stsbot.a20.review import V

counts = Counter()
seen = set()
for name in ("trials", "early", "holdout"):
    path = Path(f"experiments/box-v1.16/{name}.jsonl.gz")
    for r in read_rows(path):
        if r["panel"] == "fixed":
            continue
        seed = int(r["seed"])
        assert seed not in seen
        seen.add(seed)
        tight = r["branches"].get("tight", r)
        prefix = moves(r, "tight")[:3]
        assert prefix == r["actions"][:3] == [207, 210, 239]
        game = Runs(1, 2026, [seed], character="watcher")
        for a in prefix:
            game.step(np.array([a], np.int32))
        cards = game.observe()["cards"][0]
        deck = {V["card"][c[0]] for c in cards if c[1] == game.schema.code("loc", "DECK")}
        hits = len(deck & {"Tantrum", "TalkToTheHand"})
        picked = tight if hits else r
        counts[hits] += 1
        for f in (17, 34, 50, 55, 56, 57):
            result = tuple(int(v["floor"] >= f) for v in (r, picked, tight))
            counts[f, result] += 1
print(len(seen), [counts[i] for i in range(3)])
for f in (17, 34, 50, 55, 56, 57):
    group = {k[1]: v for k, v in counts.items() if isinstance(k, tuple) and k[0] == f}
    print(f, [sum(k[i] * n for k, n in group.items()) for i in range(3)], group)
```
