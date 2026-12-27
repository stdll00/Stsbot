"""Exhaust small Watcher Heart trees in the archived simulator, without merging states."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import replay
from scripts.watcher_coverage import sources
from scripts.watcher_witness import initial_catalog
from stsbot.a20.review import restore

DEFAULT = 32768


def explore(game, entry, *, budget=DEFAULT):
    """A death certificate requires every legal child to close with DEATH."""
    restore(game, entry)
    env = game.env
    try:
        roots = env.pool_roots([0], None)
        return traverse(game, roots, game.observe()["mask"], budget)
    finally:
        env.pool_clear()


def traverse(game, roots, masks, budget):
    env = game.env
    victory = game.schema.code("outcome", "VICTORY")
    death = game.schema.code("outcome", "DEATH")
    overflow = game.schema.col("scalars", "obs_overflow")
    stack = [(roots, masks, np.empty((1, 0), dtype=np.int16))]
    nodes = leaves = 0
    steps = 0
    result = {"status": "open", "actions": []}
    if game.observe()["scalars"][0, overflow]:
        return dict(result, reason="overflow", nodes=0, leaves=0, depth=0)
    while stack:
        parents, masks, paths = stack.pop()
        if len(parents) > 64:
            stack.append((parents[64:], masks[64:], paths[64:]))
            parents, masks, paths = parents[:64], masks[:64], paths[:64]
        # Use every action in the mask, including potion disposal and optional selections.
        rows, moves = np.nonzero(masks)
        if not masks.any(1).all():
            result["reason"] = "empty_mask"
            break
        if nodes + len(moves) > budget or env.pool_live + len(moves) > 8192:
            result["reason"] = "budget"
            break
        out = env.alloc_pool_block(len(moves))
        children = env.pool_expand(parents[rows], moves, out)
        env.pool_release(parents)
        nodes += len(moves)
        steps = max(steps, paths.shape[1] + 1)
        done = out["terminated"] > 0
        if out["error_code"].any() or out["truncated"].any():
            result["reason"] = "engine"
            break
        won = np.flatnonzero(done & (out["outcome"] == victory))
        if len(won):
            j = won[0]
            actions = [*paths[rows[j]].tolist(), int(moves[j])]
            result.update(status="win", actions=actions)
            break
        if (out["outcome"][done] != death).any():
            result["reason"] = "non_death"
            break
        if out["scalars"][~done, overflow].any():
            result["reason"] = "overflow"
            break
        env.pool_release(children[done])
        leaves += int(done.sum())
        active = np.flatnonzero(~done)
        if len(active):
            paths = np.column_stack([paths[rows[active]], moves[active].astype(np.int16)])
            stack.append((children[active], out["mask"][active], paths))
    else:
        if not leaves or env.pool_live or not nodes:
            raise ValueError("Incomplete death tree")
        result["status"] = "death"
    return dict(result, nodes=nodes, leaves=leaves, depth=steps)


def solve(job):
    name, source, budget = job
    entry = study.entrance(source)
    hp = int(entry.observation()["scalars"][0, study.s["hp"]])
    result = explore(study.game, entry, budget=budget)
    if result["actions"] and not replay(study.game, entry, result["actions"], "exact")[0]:
        raise ValueError("Invalid witness")
    return dict(seed=source["seed"], panel=name, hp=hp, budget=budget, **result)


def select(budget, seeds=None):
    if seeds:
        wanted = set(seeds)
        if len(wanted) != len(seeds):
            raise ValueError("Duplicate seed")
        jobs = [(name, row, budget) for name, row in sources() if row["seed"] in wanted]
        if len(jobs) != len(wanted):
            raise ValueError("Missing archived Heart entrance")
        return jobs
    known = initial_catalog()
    jobs = [(name, row, budget) for name, row in sources() if row["seed"] not in known]
    if len(jobs) != 568 or len(known) != 108:
        raise ValueError("Changed initial set")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=DEFAULT)
    parser.add_argument("--seed", nargs="+", help="Only these archived Watcher Heart starts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("Expected a positive transition budget")
    jobs = select(args.budget, args.seed)
    path = args.output or study.ROOT / ("selected.jsonl.gz" if args.seed else "trees.jsonl.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    counts = {"win": 0, "death": 0, "open": 0}
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for i, row in enumerate(pool.map(solve, jobs), 1):
            print(json.dumps(row, separators=(",", ":")), file=f)
            if args.seed:
                print(json.dumps(row), flush=True)
            counts[row["status"]] += 1
            if i % 32 == 0 or i == len(jobs):
                print(i, counts, flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
