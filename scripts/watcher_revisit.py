"""Revisit every unresolved Watcher Heart fight with wider searches or exhaustive trees."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_exhaust import solve as exhaust
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_late import THRESHOLD, checkpoints, run_beam
from scripts.watcher_late import jobs as previous
from scripts.watcher_proofs import LIMIT, check, save

TREE_BUDGET = 4 * LIMIT

# Entries are turns to backtrack, then the beam width and three ranking weights.
SCHEDULE = (
    (3, 448, 0.75, 5, 12),
    (5, 400, 0.25, 2.5, 29),
    (7, 480, 1.1, 3, 17),
    (2, 576, 0.15, 6, 44),
    (0, 480, 1.2, 6, 39),
    (4, 544, 0.7, 1.8, 57),
    (1, 640, 0.25, 4, 17),
    (6, 544, 0.35, 3.5, 28),
    (3, 640, 1.4, 1, 48),
    (0, 576, 0.6, 3.5, 8),
)
OPENINGS = (2, 4, 9)


def trials(saved):
    """Without a checkpoint, try three different profiles from turn one first."""
    order = range(len(SCHEDULE))
    if not saved:
        order = (*OPENINGS, *(i for i in order if i not in OPENINGS))
    for i in order:
        back, width, hand, guard, noise = SCHEDULE[i]
        if not saved and i in OPENINGS:
            back = 0
        yield back, (width, hand, guard, noise, 601 + i)


def jobs(fresh=False):
    root = PLAN.parent if fresh else DATA
    probes = records(root / ("remaining.jsonl.gz" if fresh else "size-probes.jsonl.gz"))
    rows = records(root / "late.jsonl.gz")
    for _, panel, source in previous(fresh):
        key = source["seed"]
        row = rows.pop(key)
        if row["actions"]:
            continue
        size = probes[key]["estimate"]
        if LIMIT < size <= 2 * LIMIT:
            yield panel, source, {"estimate": size}
            continue
        initial = min(t[2] for t in row["attempts"])
        # Earlier suffix trials logged the minimum HP but not the path to it.
        # Use those minima for reporting only. Restart from the actual saved path.
        suffix = [t["stats"][2] for t in row["tails"] if t["method"] == "beam"]
        low = min([initial, *suffix])
        yield panel, source, {"low": low, "initial": initial, "path": row["checkpoint"]}
    if rows:
        raise ValueError("Different set of late cases")


def solve(job):
    panel, source, info = job
    if "estimate" in info:
        tree = exhaust((panel, source, TREE_BUDGET))
        return {**check((source, tree), details=True), **info}

    entry = study.entrance(source)
    saved = bool(info["path"])
    best = info["initial"] if saved else THRESHOLD + 1
    turns = checkpoints(entry, info["path"], best) if saved else {1: (entry, [])}
    attempts = []
    actions = []
    for index, (back, params) in enumerate(trials(saved)):
        if index == len(OPENINGS) and best > THRESHOLD:
            break
        turn = max(1, max(turns) - back) if back else 1
        state, prefix = turns[turn]
        stats, near, tail = run_beam(state, params, turn)
        item = {"turn": turn, "stats": stats}
        attempts.append(item)
        if tail:
            actions = prefix + tail
            if not replay(study.game, entry, actions, "revisit")[0]:
                raise ValueError("Expected a winning suffix")
            break
        if stats[2] < best:
            best = stats[2]
            turns = checkpoints(entry, prefix + near, best)
            item["improvement"] = near
    return {
        "seed": source["seed"],
        "panel": panel,
        "prior_hp": info["low"],
        "attempts": attempts,
        "actions": actions,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or (ROOT if args.fresh else study.ROOT) / "revisit.jsonl.gz"
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(out, pool.map(solve, jobs(args.fresh)))


if __name__ == "__main__":
    main()
