"""Replay additions to the Watcher catalog and check the set searched in each pass."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_frontier import CLOSING, RESTARTS, TRIALS, remaining, unresolved
from scripts.watcher_witness import bounds_catalog, frontier_catalog, restart_catalog


def check_attempts(row, trials=TRIALS):
    attempts = row["attempts"]
    if not (1 <= len(attempts) <= len(trials)):
        raise ValueError("Unexpected number of passes")
    if not row["actions"] and len(attempts) != len(trials):
        raise ValueError("Unfinished search")
    if any(nodes < 1 or not 1 <= t <= 20 for nodes, t in attempts):
        raise ValueError("Invalid search volume")
    return len(attempts)


def check_short(root, trees):
    """Check coverage and accounting for the larger, still incomplete death trees."""
    paths = records(DATA / "paths.jsonl.gz")
    selected = {
        s
        for s, row in paths.items()
        if not row["actions"] and trees[s]["hp"] <= 4 and max(t for _, _, t in row["attempts"]) <= 2
    }
    rows = records(root / "short.jsonl.gz")
    if rows.keys() != selected:
        raise ValueError("Incorrect low-HP subset")
    for seed, row in rows.items():
        original = trees[seed]
        if (
            row["hp"] != original["hp"]
            or row["panel"] != original["panel"]
            or row["budget"] != 262144
            or not original["nodes"] < row["nodes"] <= row["budget"]
            or not original["leaves"] <= row["leaves"] < row["nodes"]
            or row["depth"] < original["depth"]
            or row["actions"]
            or row["status"] != "open"
            or row["reason"] != "budget"
        ):
            raise ValueError("Unexpected exploration of a short fight")
    return {
        "seeds": sorted(selected, key=int),
        "nodes": sum(r["nodes"] for r in rows.values()),
        "leaves": sum(r["leaves"] for r in rows.values()),
    }


def verify(root, restarts=False, *, closing=False):
    study.setup()
    prior = json.loads((DATA / "bounds.json").read_text(encoding="utf8"))
    trees = records(DATA / "trees.jsonl.gz")
    if closing:
        groups = json.loads((DATA / "restarts.json").read_text(encoding="utf8"))["groups"]
        known = set(restart_catalog())
        jobs = remaining(closing=True)
        method, schedule = "closing", CLOSING
    elif restarts:
        groups = json.loads((DATA / "frontier.json").read_text(encoding="utf8"))["groups"]
        known = set(frontier_catalog())
        jobs = remaining()
        method, schedule = "restarts", RESTARTS
    else:
        groups = prior["groups"]
        known = set(bounds_catalog())
        jobs = [(None, panel, source) for panel, source in unresolved()]
        method, schedule = "frontier", TRIALS
    forced = set(prior["forced_deaths"])
    rows = records(root / f"{method}.jsonl.gz")
    if known & rows.keys() or forced & rows.keys() or len(rows) != len(jobs):
        raise ValueError("Incorrect evaluation set")
    if not closing and len(jobs) != groups["all"]["open"]:
        raise ValueError("Missing unresolved entrances")
    trials = [Counter() for _ in schedule]
    turns = {}
    new = []
    for last, panel, source in jobs:
        seed = source["seed"]
        row = rows.pop(seed)
        n = check_attempts(row, schedule)
        if row["panel"] != panel or row.get("prior_turn") != last:
            raise ValueError("Incorrect panel or previous search depth")
        if last is not None:
            band = turns.setdefault(str(last), {"n": 0, "wins": 0})
            band["n"] += 1
            band["wins"] += int(bool(row["actions"]))
        for i, (nodes, _) in enumerate(row["attempts"]):
            trials[i]["starts"] += 1
            trials[i]["nodes"] += nodes
        if not row["actions"]:
            continue
        entry = study.entrance(source)
        hp = int(entry.observation()["scalars"][0, study.s["hp"]])
        if hp != trees[seed]["hp"] or not replay(study.game, entry, row["actions"], method)[0]:
            raise ValueError("Invalid victory")
        trials[n - 1]["wins"] += 1
        new.append(seed)
        for key in ("all", panel, hp_band(hp)):
            groups[key]["open"] -= 1
            groups[key]["wins"] += 1
            groups[key][method] = groups[key].get(method, 0) + 1
    if rows or len(known) + len(new) != groups["all"]["wins"]:
        raise ValueError("Unexpected entrance")
    summary = {"groups": groups, "passes": trials, "new": new}
    if restarts or closing:
        summary["by_prior_turn"] = turns
    else:
        summary["short"] = check_short(root, trees)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--restarts", action="store_true")
    stage.add_argument("--closing", action="store_true")
    args = p.parse_args()
    result = verify(args.root, args.restarts, closing=args.closing)
    name = "closing" if args.closing else "restarts" if args.restarts else "frontier"
    report = DATA / (name + ".json")
    if args.root == DATA and result != json.loads(report.read_text(encoding="utf8")):
        raise ValueError("Different report")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
