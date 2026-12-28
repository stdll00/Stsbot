"""Check Watcher near-win replays and independently enumerate every claimed forced loss."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_late import check_stats
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN
from scripts.watcher_late import THRESHOLD, checkpoints
from scripts.watcher_proofs import check
from scripts.watcher_revisit import OPENINGS, SCHEDULE, TREE_BUDGET, jobs, solve, trials


def check_tree(source, row, info, hp, certify):
    if row["estimate"] != info["estimate"]:
        raise ValueError("Inconsistent size estimate")
    return check_exhaustion(source, row, hp, TREE_BUDGET, certify)


def check_exhaustion(source, row, hp, limit, certify):
    """Only a complete tree can turn an unresolved entrance into a forced death."""
    status = row["status"]
    if (
        row["hp"] != hp
        or row["budget"] != limit
        or not 0 <= row["leaves"] < row["nodes"] <= limit
        or not 1 <= row["depth"] <= row["nodes"]
        or status not in {"win", "death", "open"}
        or bool(row["actions"]) != (status == "win")
        or row.get("reason") != ("budget" if status == "open" else None)
        or ("by_last_decision" in row) != (status == "death")
    ):
        raise ValueError("Inconsistent larger tree")
    if status == "death":
        turns = row["by_last_decision"]
        if (
            not turns
            or not row["leaves"]
            or any(type(g["deaths"]) is not int or g["deaths"] < 0 for g in turns.values())
            or sum(g["deaths"] for g in turns.values()) != row["leaves"]
        ):
            raise ValueError("Wrong number of terminal deaths")
        if certify:
            actual = check((source, row), details=True)["by_last_decision"]
            if {str(k): v for k, v in actual.items()} != turns:
                raise ValueError("Different final decisions")
    return status


def check_paths(entry, row, info):
    steps = row["attempts"]
    moves = row["actions"]
    saved = bool(info["path"])
    if (
        row["prior_hp"] != info["low"]
        or not 1 <= len(steps) <= len(SCHEDULE)
        or saved != (info["initial"] <= THRESHOLD)
        or "status" in row
    ):
        raise ValueError("Incomplete revisit")
    best = info["initial"] if saved else THRESHOLD + 1
    turns = checkpoints(entry, info["path"], best) if saved else {1: (entry, [])}
    schedule = list(trials(saved))
    for i, step in enumerate(steps):
        if i == len(OPENINGS) and best > THRESHOLD:
            raise ValueError("No checkpoint to revisit")
        back = schedule[i][0]
        turn = max(1, max(turns) - back) if back else 1
        check_stats(step["stats"])
        if step["turn"] != turn or step["stats"][1] < turn:
            raise ValueError("Wrong restart turn")
        prefix = turns[turn][1]
        win = bool(moves) and i == len(steps) - 1
        improved = step["stats"][2] < best and not win
        if improved != ("improvement" in step) or (improved and not step["improvement"]):
            raise ValueError("Missing or unexpected improvement")
        if improved:
            best = step["stats"][2]
            turns = checkpoints(entry, prefix + step["improvement"], best)
        if win and (moves[: len(prefix)] != prefix or len(moves) <= len(prefix)):
            raise ValueError("Wrong winning prefix")
    expected = len(SCHEDULE) if best <= THRESHOLD else len(OPENINGS)
    if not moves and len(steps) != expected:
        raise ValueError("Incomplete revisit")
    return "win" if moves else "open"


def verify(root, fresh=False, *, seed=None, recompute=False, certify=True):
    prior = PLAN.parent if fresh else DATA
    groups = json.loads((prior / "late.json").read_text(encoding="utf8"))["groups"]
    rows = records(root / "revisit.jsonl.gz")
    study.setup()
    near = Counter()
    openings = Counter()
    by_hp = {k: Counter() for k in ("1-100", "101-200", "201-300")}
    trees = Counter()
    wins, forced = [], []
    for job in jobs(fresh):
        panel, source, info = job
        key = source["seed"]
        row = rows.pop(key)
        if seed and seed != key:
            continue
        if row["panel"] != panel:
            raise ValueError("Wrong revisit cohort")
        entry = study.entrance(source)
        hp = int(entry.observation()["scalars"][0, study.s["hp"]])
        if "estimate" in info:
            result = check_tree(source, row, info, hp, certify)
            trees["starts"] += 1
            trees["nodes"] += row["nodes"]
            trees[result] += 1
            if result == "death":
                trees["death_nodes"] += row["nodes"]
                trees["death_leaves"] += row["leaves"]
        else:
            result = check_paths(entry, row, info)
            counts = near if info["path"] else openings
            counts["starts"] += 1
            counts[result] += 1
            counts["attempts"] += len(row["attempts"])
            counts["nodes"] += sum(step["stats"][0] for step in row["attempts"])
            if info["path"]:
                low = info["low"]
                band = "1-100" if low <= 100 else "101-200" if low <= 200 else "201-300"
                by_hp[band]["starts"] += 1
                by_hp[band][result] += 1
            elif len(row["attempts"]) > len(OPENINGS):
                openings["revisited"] += 1
        if result == "win":
            if not replay(study.game, entry, row["actions"], "revisit")[0]:
                raise ValueError("Invalid victory")
            if recompute and solve(job) != row:
                raise ValueError("Different winning search")
            wins.append(key)
        elif result == "death":
            forced.append(key)
        if seed:
            return row
        if result != "open":
            field = "wins" if result == "win" and not fresh else result
            for name in ["all", hp_band(hp)] if fresh else ["all", panel, hp_band(hp)]:
                group = groups[name]
                group["open"] -= 1
                group[field] = group.get(field, 0) + 1
    if rows or seed:
        raise ValueError("Different revisit seeds")
    return {
        "groups": groups,
        "near": near,
        "openings": openings,
        "prior_heart_hp": by_hp,
        "trees": trees,
        "new": wins,
        "forced": forced,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--recompute", action="store_true", help="Repeat the successful searches")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    original = PLAN.parent if args.fresh else DATA
    root = args.root or original
    report = verify(root, args.fresh, seed=args.seed, recompute=args.recompute)
    if (
        root == original
        and not args.seed
        and report != json.loads((root / "revisit.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Wrong revisit summary")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
