"""Check the larger Watcher Heart trees independently of batched enumeration."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_fresh import PLAN
from scripts.watcher_proofs import check
from scripts.watcher_resolution import measure, unresolved, validate


def cases(rows, fresh):
    root = PLAN.parent if fresh else DATA
    initial = records(root / ("battles.jsonl.gz" if fresh else "trees.jsonl.gz"))
    remaining = set(rows)
    for job in unresolved(fresh):
        key = job[1]["seed"]
        if key not in remaining:
            raise ValueError("Missing open entrance")
        remaining.remove(key)
        row = rows[key]
        outcome = validate(job, row)
        if outcome != "skipped" and row["tree"]["hp"] != initial[key]["hp"]:
            raise ValueError("Different initial HP")
        yield job, row, outcome
    if remaining:
        raise ValueError("Unexpected entrance")


def summarize(rows, fresh=False):
    parent = PLAN.parent if fresh else DATA
    groups = json.loads((parent / "resources.json").read_text(encoding="utf8"))["groups"]
    if groups["all"]["open"] != len(rows):
        raise ValueError("Different number of open entrances")
    counts = Counter()
    retried = Counter()
    latest = Counter()
    forced = []
    won = []
    for (panel, source, prior), row, result in cases(rows, fresh):
        counts["probed"] += 1
        counts[result] += 1
        if prior >= 1 << 21:
            retried[result] += 1
        if result == "skipped":
            continue
        tree = row["tree"]
        counts["searched"] += 1
        counts["nodes"] += tree["nodes"]
        if result == "open":
            continue
        if result == "death":
            counts["death_nodes"] += tree["nodes"]
            counts["death_leaves"] += tree["leaves"]
            # Each fight contributes once, however many losing trajectories it has.
            last = max(int(t) for t, v in tree["by_last_decision"].items() if v["deaths"])
            latest[str(last)] += 1
            forced.append(source["seed"])
        else:
            won.append(source["seed"])
        field = "wins" if not fresh and result == "win" else result
        for label in ["all", hp_band(tree["hp"])] + ([] if fresh else [panel]):
            group = groups[label]
            group["open"] -= 1
            group[field] = group.get(field, 0) + 1
    return {
        "groups": groups,
        "counts": counts,
        "previous_large_search": retried,
        "latest_decision_in_forced_losses": dict(sorted(latest.items(), key=lambda p: int(p[0]))),
        "forced": forced,
        "new": won,
    }


def verify(case, *, remeasure):
    job, row, result = case
    if remeasure and measure(job) != {k: v for k, v in row.items() if k != "tree"}:
        raise ValueError("Different repeated estimate")
    if result != "skipped":
        # Copies of individual episodes traverse every edge of a claimed forced loss.
        expected = row["tree"]
        actual = check((job[1], expected), details=True)
        if result == "death":
            turns = {str(k): v for k, v in actual["by_last_decision"].items()}
            if turns != expected["by_last_decision"]:
                raise ValueError("Different final decisions")
    return row["seed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--remeasure", action="store_true", help="Also repeat all size probes")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    original = PLAN.parent if args.fresh else DATA
    root = args.root or original
    rows = records(root / "resolution.jsonl.gz")
    if args.seed:
        if args.seed not in rows:
            p.error("Seed outside the unresolved cohort")
        case = next(c for c in cases(rows, args.fresh) if c[1]["seed"] == args.seed)
        study.setup()
        verify(case, remeasure=True)
        print(json.dumps(case[1], indent=2))
        return
    report = summarize(rows, args.fresh)
    if root == original and report != json.loads(
        (root / "resolution.json").read_text(encoding="utf8")
    ):
        raise ValueError("Different resolution report")
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        work = (c for c in cases(rows, args.fresh) if args.remeasure or c[2] != "skipped")
        for key in pool.map(partial(verify, remeasure=args.remeasure), work):
            print(key, flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
