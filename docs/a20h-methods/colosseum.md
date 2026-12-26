# コロシアムの再集計手順

[探索開始時点の比較に戻る](ironclad.md#致死ターンの前から探索を始める)

リポジトリ直下で次の例を `uv run --locked python` で実行する。参照するのは元の[敗戦記録](../../experiments/ironclad/losses/records.jsonl.gz)と[集計表](../../experiments/ironclad/losses/losses.csv)。当該3ランで最後の戦闘の2・3ターン目が末尾の2区間であることを利用する。ほかの連戦では最終戦に2ターンあることを先に確かめる。

出力は9行とも `DEATH`。続く2つの集計は（旧, 新）をキーにした件数で、空欄は除外する。3件の変更はメモリ上だけで行う。

```python
import csv
import gzip
import json
from collections import Counter
import numpy as np
from stsbot.a20 import review as rv

base = "experiments/ironclad/losses/"
with open(base + "losses.csv", encoding="utf-8") as f:
    rows = {int(r["index"]): r for r in csv.DictReader(f)}
with gzip.open(base + "records.jsonl.gz", "rt") as f:
    records = [r for r in map(json.loads, f) if r["last_encounter"] == "Colosseum Nobs"]
assert len(records) == 3
for r in records:
    game = rv.Runs(1, r["seed"])
    plan = rv.TurnSearch(game, width=8, depth=10)
    pattern = rv.Rescue(game, rv.heart.select).planner
    obs = rv.heart.trace_ironclad(r, game.schema, ["intents"])
    s = obs["scalars"]
    idx = np.flatnonzero((s[:, plan.s["floor"]] == r["floor"]) &
                         (s[:, plan.s["decision_kind"]] == plan.combat))
    turns = s[idx, plan.s["turn"]]
    starts = idx[np.r_[True, np.diff(turns) != 0]]
    for i, key in zip(starts[-2:], ["prior_win", "last_win"]):
        ep = rv.EnvEpisode(rv.CONFIG, r["game_seed"])
        for a in r["actions"][:i]:
            ep.step(a)
        for first in [None, pattern]:
            if first and (key == "last_win" or not pattern.attacks(obs)[i].any()):
                continue
            name = "pattern_win" if first else key
            result = rv.branch(game, ep, r, int(i), name, plan, first_turn=first)
            print(r["index"], i, name, result["result"])
            rows[r["index"]][name] = str(int(result["won"]))

for a, b in [("last_win", "prior_win"), ("prior_win", "pattern_win")]:
    print(a, b, Counter((r[a], r[b]) for r in rows.values() if r[a] and r[b]))
```
