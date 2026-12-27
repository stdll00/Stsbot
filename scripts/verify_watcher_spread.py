"""Replay both hand-diversity experiments on the original 676 decision points."""

import argparse
import json
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_coverage import original_stats
from scripts.verify_watcher_lines import DATA, paired, records, replay
from scripts.watcher_coverage import sources
from scripts.watcher_fresh import PLAN
from scripts.watcher_witness import initial_catalog

MODES = ("spread12", "spread24")


def verify(root):
    study.setup()
    primary = records(DATA / "rows.jsonl.gz")
    before = records(DATA / "continued.jsonl.gz") | records(DATA / "repeat.jsonl.gz")
    prior = json.loads((DATA / "bounds.json").read_text(encoding="utf8"))
    known = set(initial_catalog()) | set(prior["additional_wins"])
    rows = {name: records(root / (name + ".jsonl.gz")) for name in MODES}
    wins = {k: set() for k in ("continued", *MODES)}
    cost = dict.fromkeys(wins, 0)
    for panel, source in sources():
        key = source["seed"]
        won, nodes = original_stats(primary, before.pop(key), key)
        cost["continued"] += nodes
        if won:
            wins["continued"].add(key)
        entry = study.entrance(source)
        for mode in MODES:
            row = rows[mode].pop(key)
            if row["mode"] != mode or row["panel"] != panel:
                raise ValueError("Changed public method or panel")
            cost[mode] += row["stats"]["nodes"]
            if replay(study.game, entry, row["moves"], mode, row["stats"])[0]:
                wins[mode].add(key)
    if before or any(rows.values()) or len(known) != 178:
        raise ValueError("Changed development corpus")
    return {
        "continued": len(wins["continued"]),
        "nodes": cost,
        "paired": {name: paired(wins["continued"], wins[name]) for name in MODES},
        "new_since_bounds": sorted(set.union(*wins.values()) - known, key=int),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PLAN.parent)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = verify(args.root)
    if args.root == PLAN.parent and result != json.loads(
        (args.root / "spread.json").read_text(encoding="utf8")
    ):
        raise ValueError("Different hand-diversity results")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
