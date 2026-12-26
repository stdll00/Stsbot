# 心臓戦の初手を別モデルで選ぶ手順

[判定に戻る](ironclad.md#心臓戦の初手だけ別モデルに任せる)

リポジトリ直下から `uv run --locked python` で実行する。初回は公開モデルを取得し、ファイルのハッシュを検証する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。出力は比較元の重み、変更した件数、元の勝ち数・戦闘数と変更例の勝敗。

```python
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
from stsbot.a20 import review as rv, teacher

root = Path("runs/a20/teacher")
teacher.prepare(root)
game = rv.Runs(1, 2026)
floor = game.schema.col("scalars", "floor")
kind = game.schema.col("scalars", "decision_kind")
combat = game.schema.code("decision_kind", "COMBAT_TURN")

for src, alt, data in [
    ("transfer", "dagger", "records.jsonl"),
    ("dagger", "transfer", "comparison/dagger100.jsonl.gz"),
]:
    rv.heart._init(root, Path(f"models/a20/{alt}.npz"), "ironclad")
    opener = gzip.open if data.endswith("gz") else open
    changes = []
    counts = Counter()
    with opener(Path("experiments/ironclad") / data, "rt", encoding="utf-8") as stream:
        for r in map(json.loads, stream):
            counts["original"] += r["heart_killed"]
            obs = rv.heart.trace_ironclad(r, game.schema, [])
            st = obs["scalars"]
            ix = np.flatnonzero((st[:, floor] == 56) & (st[:, kind] == combat))
            if not len(ix):
                continue
            counts["fights"] += 1
            i = int(ix[0])
            ep = rv.EnvEpisode(rv.CONFIG, r["game_seed"])
            for a in r["actions"][:i]:
                ep.step(a)
            rv.restore(game, ep)
            pick = rv.heart.select(rv.snapshot(game), combat)
            if pick != r["actions"][i]:
                changes.append((r, i, pick))

    rv.heart._init(root, Path(f"models/a20/{src}.npz"), "ironclad")
    for r, i, pick in changes:
        trial = rv.isolate(r, i, pick, "other")
        assert trial["original_reproduced"] and trial["result"] != "LIMIT"
        q = rv.finish(r, trial)
        counts[r["heart_killed"], q["heart_killed"]] += 1
        if q["heart_killed"] != r["heart_killed"]:
            print(src, r["index"], i, r["heart_killed"], q["heart_killed"])
    print(src, len(changes), counts)
```
