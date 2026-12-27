"""Repeat a fixed public opening on a disjoint archive and test continuing search on turn 4."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.watcher_archive import archived, primary


def archives():
    seen = {int(row["seed"]) for row in primary()}
    for index, (label, seed, actions) in enumerate(archived()):
        if seed in seen:
            raise ValueError("Duplicate start in replication set")
        seen.add(seed)
        yield {"seed": str(seed), "group": label, "baseline": actions, "index": index}


@torch.inference_mode()
def evaluate(row):
    ep = study.entrance(row)
    if ep is None:
        return None
    seed = str(row["seed"])
    if "opening" in row:
        # The existing public action prefix is fixed before this follow-up experiment.
        # Walk only to turn four. No choice uses any future action from the record.
        source = row["opening"]
        branch = ep.copy()
        moves = []
        for action in source["policy"]:
            if branch.observation()["scalars"][0, study.s["turn"]] >= 4:
                break
            moves.append(action)
            if branch.step(action):
                if source["stats"]["policy"]["hp4"] is not None:
                    raise ValueError("Premature termination")
                return {
                    "seed": seed,
                    "continued": moves,
                    "stats": {"continued": source["stats"]["policy"]},
                }
        c, continued = study.play(ep, prefix=moves, later=True)
        return {"seed": seed, "continued": c, "stats": {"continued": continued}}
    a, control = study.play(ep)
    b, policy = study.play(ep, public=True)
    # Repeat without an oracle prefix, including the first three turns.
    c, continued = study.play(ep, public=True, later=True) if policy["hp4"] else (b, policy)
    if (policy["hp4"], policy["boss4"]) != (continued["hp4"], continued["boss4"]):
        raise ValueError("Turn four state changed")
    return {
        "seed": seed,
        "group": row["group"],
        "control": a,
        "policy": b,
        "continued": c,
        "stats": {"control": control, "policy": policy, "continued": continued},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--primary", action="store_true")
    args = p.parse_args()
    start = time.perf_counter()
    if args.primary:
        records = {r["seed"]: r for r in read_rows(study.ROOT / "rows.jsonl.gz")}
        inputs = (dict(r, opening=records[r["seed"]]) for r in primary() if r["seed"] in records)
    else:
        inputs = archives()
    path = study.ROOT / ("continued.jsonl.gz" if args.primary else "repeat.jsonl.gz")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    wins = [0] if args.primary else [0, 0, 0]
    n = 0
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for r in pool.map(evaluate, inputs):
            if r is None:
                continue
            n += 1
            for i, stat in enumerate(r["stats"].values()):
                wins[i] += stat["win"]
            print(json.dumps(r, separators=(",", ":")), file=f)
            if n % 16 == 0:
                f.flush()
                print(n, wins, round(time.perf_counter() - start, 1), flush=True)
    if n != (408 if args.primary else 268):
        raise ValueError("Incomplete replication set")
    tmp.replace(path)
    print(n, wins, time.perf_counter() - start)


if __name__ == "__main__":
    main()
