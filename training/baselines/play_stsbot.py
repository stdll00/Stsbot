"""Play Stsbot's frozen Defect policy (defect-act1 --endgame) under common.env_config on fixed seeds.

Reads a Stsbot checkout and changes nothing in it. Finished batches are kept in --parts, so a stopped
run can be continued with the same command. Seed base 88002 is the final exam and is refused.
"""

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
STATS = ("act", "floor", "hp", "heart_killed", "decisions")


def batch(task):
    repo, native, seed, indices, part = task
    os.chdir(repo)
    sys.path.insert(0, repo)
    import torch
    from a20train.common import env_config
    from sts_env import eval_seed

    from stsbot.a20 import environment
    from stsbot.a20.evaluate import SmallPolicy
    from stsbot.a20.student import Student

    torch.set_num_threads(1)
    if not native:
        environment.config_for = lambda character, *, ascension=20: env_config(character)
    began = time.time()
    seeds = [int(eval_seed(seed, i)) for i in indices]
    games = environment.Runs(len(seeds), 0, seeds, "defect")
    policy = SmallPolicy(
        games, Student.load("models/a20/defect/keyed.npz", "defect"), "defect-act1"
    )
    policy.defect.use_endgame_policy()
    schema = games.schema
    keys = [schema.col("scalars", f"{c}_key") for c in ("ruby", "emerald", "sapphire")]
    active = np.ones(len(seeds), bool)
    actions, rows = [[] for _ in seeds], []
    while active.any():
        held = games.observe()["scalars"][:, keys].sum(1)
        chosen = np.asarray(policy.actions(active)[0])
        for i in np.flatnonzero(active):
            actions[i].append(int(chosen[i]))
        result = games.step(chosen)
        for i in np.flatnonzero(active & (result["terminated"] > 0)):
            r = games.result(i)
            rows.append(
                dict(
                    index=int(indices[i]),
                    game_seed=str(seeds[i]),
                    **{k: r[k] for k in STATS},
                    keys=int(held[i]),
                    outcome=r["outcome"],
                    actions=actions[i],
                )
            )
            active[i] = False
    part = Path(part)
    temp = part.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["index"])))
    os.replace(temp, part)
    return len(rows), time.time() - began


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True, help="checkout of Stsbot")
    p.add_argument("--seed", type=int, default=88001)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--native", action="store_true", help="use Stsbot's own environment settings")
    p.add_argument("--parts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--actions", type=Path, help="also keep every action (.jsonl.gz)")
    a = p.parse_args()
    if a.seed == 88002:
        p.error("88002 is the final exam")
    a.parts.mkdir(parents=True, exist_ok=True)
    parts, tasks = [], []
    for i in range(a.start, a.start + a.episodes, a.batch):
        indices = list(range(i, min(i + a.batch, a.start + a.episodes)))
        part = (
            a.parts.resolve() / f"{'native-' if a.native else ''}{a.seed}-{i}-{len(indices)}.jsonl"
        )
        parts.append(part)
        if not part.exists():
            tasks.append((str(a.repo.resolve()), a.native, a.seed, indices, str(part)))
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(batch, t) for t in tasks]):
            print(*f.result(), flush=True)
    rows = [json.loads(line) for part in parts for line in part.read_text().splitlines()]
    if [r["index"] for r in rows] != list(range(a.start, a.start + a.episodes)):
        raise SystemExit("Missing runs")
    if a.actions:
        with gzip.open(a.actions, "wt", encoding="utf8") as f:
            f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    from a20train.common import dump, summary

    dump(a.output, [{k: v for k, v in r.items() if k != "actions"} for r in rows])
    print(summary(rows))


if __name__ == "__main__":
    main()
