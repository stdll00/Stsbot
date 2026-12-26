# 40階の想起を比較する手順

[判定に戻る](ironclad.md#赤の鍵を40階で先に取る)

次の例をリポジトリ直下から `uv run --locked python` で実行する。初回は `teacher.prepare` が公開モデルを取得してハッシュを検証する。実測時は `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` を各1に設定した。

出力はモデル・index・前倒しの有無・最終階・HP・鍵数・心臓撃破。対照は40階から再推論して保存済みの全行動と比較する。試作は40階の想起を1手だけ指定し、両者とも以降は同じモデルと鍵補助を使う。

```python
import gzip
import json
from pathlib import Path
import numpy as np
from stsbot.a20 import heart, teacher
from stsbot.a20.environment import Runs
from stsbot.a20.keys import KeyGuard

root = Path("runs/a20/teacher")
teacher.prepare(root)
schema = Runs(1, 2026).schema
guard = KeyGuard(schema)
for model, path in [("transfer", "losses/changed.jsonl"),
                    ("dagger", "survival/dagger-keys.jsonl.gz")]:
    heart._init(root, Path(f"models/a20/{model}.npz"), "ironclad")
    opener = gzip.open if path.endswith(".gz") else open
    with opener(Path("experiments/ironclad") / path, "rt", encoding="utf-8") as stream:
        records = [r for r in map(json.loads, stream) if r["intervention"]["reason"] == "ruby"]
    for r in records:
        obs = heart.trace_ironclad(r, schema, ["options"])
        st = obs["scalars"]
        i = int(np.flatnonzero(
            (st[:, guard.s["floor"]] == 40) &
            (st[:, guard.s["decision_kind"]] == guard.choices["CAMPFIRE"])
        )[0])
        row = {k: v[i] for k, v in obs.items()}
        recall, = guard._offers(row, "CAMPFIRE", guard.recall)
        for extra in ([], [int(recall)]):
            prefix = iter(r["actions"][:i] + extra)

            def play(o, screen):
                a = next(prefix, None)
                return guard.choose(o, screen, heart.select) if a is None else a

            q = heart.run(r["seed"], r["index"], play)
            heart.replay(q)
            assert extra or q["actions"] == r["actions"]
            print(model, r["index"], bool(extra), q["floor"], q["hp"], q["keys"], q["heart_killed"])
```

## 40階の情報だけで選ぶ追試

[全開始での判定](ironclad.md#想起できる全ランで前倒しする)を再現する場合は、上の例の `guard = KeyGuard(schema)` まで実行し、以降を次で置き換える。元の勝敗は全100件から集計する。出力された行だけを変更後の勝敗に置き換え、それ以外の結果を維持する。

```python
for model, path in [("transfer", "records.jsonl"),
                    ("dagger", "comparison/dagger100.jsonl.gz")]:
    weights = Path(f"models/a20/{model}.npz")
    heart._init(root, weights, "ironclad")
    records = heart.read_records([Path("experiments/ironclad") / path],
                                 weights, 2026, 0, 100, "ironclad")
    for r in records:
        obs = heart.trace_ironclad(r, schema, ["options"])
        st = obs["scalars"]
        steps = np.flatnonzero(
            (st[:, guard.s["floor"]] == 40) &
            (st[:, guard.s["decision_kind"]] == guard.choices["CAMPFIRE"])
        )
        if not len(steps):
            continue
        i = int(steps[0])
        row = {k: v[i] for k, v in obs.items()}
        options = guard._offers(row, "CAMPFIRE", guard.recall)
        if not options or r["actions"][i] in options:
            continue
        prefix = iter(r["actions"][:i])

        def play(o, screen):
            a = next(prefix, None)
            if a is not None:
                return a
            if o["scalars"][guard.s["floor"]] == 40 and screen == guard.choices["CAMPFIRE"]:
                assert heart.select(o, screen) == r["actions"][i]
                return int(options[0])
            return heart.select(o, screen)

        q = heart.run(r["seed"], r["index"], play)
        heart.replay(q)
        assert q["actions"][:i + 1] == r["actions"][:i] + [int(options[0])]
        print(model, r["index"], r["heart_killed"], q["heart_killed"], q["floor"])
```
