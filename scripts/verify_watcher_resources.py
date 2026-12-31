"""Replay the additional Watcher wins and verify the recorded resource searches."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_guided import check_round
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN
from scripts.watcher_misses import first_difference
from scripts.watcher_resources import PROFILES, jobs, retry, solve, stage


def check(job, row, *, wide=False, recompute=False):
    panel, source, path, low = job
    if (row["seed"], row["panel"], row["low"]) != (source["seed"], panel, low):
        raise ValueError("Different resource entrance")
    if "status" in row:
        raise ValueError("Beam search cannot certify a forced outcome")
    attempts = row["attempts"]
    if not attempts or len(attempts[0]) != 6:
        raise ValueError("Missing first resource attempt")
    count = len(PROFILES) if retry(wide, low, attempts[0][-1]) else 1
    entry = study.entrance(source)
    moves = row["actions"]
    _, best = check_round(
        entry,
        path,
        low,
        row,
        range(count),
        moves,
        start_for=lambda _, index: PROFILES[index][0],
    )
    if moves:
        turn = row["attempts"][-1][4]
        if not replay(study.game, entry, moves, stage(wide), expected_turn=turn)[0]:
            raise ValueError("Not a Heart victory")
    if recompute and solve(job, wide=wide) != row:
        raise ValueError("Different resource search")
    return int(entry.observation()["scalars"][0, study.s["hp"]]), best


def verify(root, fresh=False, *, wide=False, seed=None, recompute=False):
    original = PLAN.parent if fresh else DATA
    parent = "resolution" if wide else "guided"
    groups = json.loads((original / f"{parent}.json").read_text(encoding="utf8"))["groups"]
    rows = records(root / f"{stage(wide)}.jsonl.gz")
    counts = Counter()
    wins = []
    details = []
    study.setup()
    for job in jobs(fresh, wide=wide):
        panel, source, path, low = job
        key = source["seed"]
        if seed is not None and seed != key:
            continue
        row = rows.pop(key)
        hp, best = check(job, row, wide=wide, recompute=recompute)
        if seed is not None:
            return row
        counts["starts"] += 1
        if wide and len(row["attempts"]) > 1:
            counts["retried"] += 1
        counts["attempts"] += len(row["attempts"])
        counts["nodes"] += sum(t[3] for t in row["attempts"])
        if row["actions"]:
            wins.append(key)
            step = first_difference(path, row["actions"]) + 1
            details.append({"seed": key, "step": step, "profile": row["attempts"][-1][0]})
            for label in ["all", hp_band(hp)] + ([] if fresh else [panel]):
                group = groups[label]
                group["open"] -= 1
                field = "win" if fresh else "wins"
                group[field] = group.get(field, 0) + 1
        elif best < low:
            counts["improved_open"] += 1
    if rows or seed is not None:
        raise ValueError("Unexpected resource seeds")
    return {"groups": groups, "counts": counts, "new": wins, "details": details}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--wide", action="store_true", help="Check the wider cohort above 100 HP")
    p.add_argument("--root", type=Path)
    p.add_argument("--recompute", action="store_true", help="Repeat all selected searches")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    original = PLAN.parent if args.fresh else DATA
    root = args.root or original
    report = verify(root, args.fresh, wide=args.wide, seed=args.seed, recompute=args.recompute)
    if (
        root == original
        and args.seed is None
        and report != json.loads((root / f"{stage(args.wide)}.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different resource summary")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
