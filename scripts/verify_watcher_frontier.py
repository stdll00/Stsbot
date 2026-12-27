"""Replay additions to the Watcher catalog and check the set searched in each pass."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_frontier import TRIALS, unresolved
from scripts.watcher_witness import bounds_catalog


def check_attempts(row):
    attempts = row["attempts"]
    if not (1 <= len(attempts) <= len(TRIALS)):
        raise ValueError("Unexpected number of passes")
    if not row["actions"] and len(attempts) != len(TRIALS):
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


def verify(root):
    study.setup()
    prior = json.loads((DATA / "bounds.json").read_text(encoding="utf8"))
    trees = records(DATA / "trees.jsonl.gz")
    groups = prior["groups"]
    known = set(bounds_catalog())
    forced = set(prior["forced_deaths"])
    rows = records(root / "frontier.jsonl.gz")
    if known & rows.keys() or forced & rows.keys() or len(rows) != groups["all"]["open"]:
        raise ValueError("Incorrect evaluation set")
    trials = [Counter() for _ in TRIALS]
    new = []
    for panel, source in unresolved():
        seed = source["seed"]
        row = rows.pop(seed)
        n = check_attempts(row)
        if row["panel"] != panel:
            raise ValueError("Incorrect panel")
        for i, (nodes, turns) in enumerate(row["attempts"]):
            trials[i]["starts"] += 1
            trials[i]["nodes"] += nodes
        if not row["actions"]:
            continue
        entry = study.entrance(source)
        hp = int(entry.observation()["scalars"][0, study.s["hp"]])
        if hp != trees[seed]["hp"] or not replay(study.game, entry, row["actions"], "frontier")[0]:
            raise ValueError("Invalid victory")
        trials[n - 1]["wins"] += 1
        new.append(seed)
        for key in ("all", panel, hp_band(hp)):
            groups[key]["open"] -= 1
            groups[key]["wins"] += 1
            groups[key]["frontier"] = groups[key].get("frontier", 0) + 1
    if rows or len(known) + len(new) != groups["all"]["wins"]:
        raise ValueError("Unexpected entrance")
    return {"groups": groups, "passes": trials, "new": new, "short": check_short(root, trees)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = verify(args.root)
    if args.root == DATA and result != json.loads(
        (DATA / "frontier.json").read_text(encoding="utf8")
    ):
        raise ValueError("Different report")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
