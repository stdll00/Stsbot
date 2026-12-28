"""Audit new Watcher witnesses and tally proven wins, forced deaths, and undecided starts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_coverage import sources
from scripts.watcher_paths import PROFILES
from scripts.watcher_witness import bounds_catalog, initial_catalog


def certify(entry, expected, overflow, *, visit=None):
    """Use copied episodes and single actions, independently of the batched pool traversal."""
    stack = [(entry.copy(), 0)]
    nodes = leaves = depth = 0
    while stack:
        state, level = stack.pop()
        obs = state.observation()
        actions = np.flatnonzero(obs["mask"][0])
        if obs["scalars"][0, overflow] or not len(actions):
            raise ValueError("Cannot certify an incomplete state")
        before = leaves
        for a in actions:
            child = state.copy()
            if child.step(int(a)):
                if child.truncated or child.terminal != "DEATH":
                    raise ValueError("Not every leaf was a death")
                leaves += 1
            else:
                stack.append((child, level + 1))
            nodes += 1
            depth = max(depth, level + 1)
            if nodes > expected["nodes"]:
                raise ValueError("More legal transitions than recorded")
        if visit is not None:
            visit(obs, leaves - before)
    if (nodes, leaves, depth) != (expected["nodes"], expected["leaves"], expected["depth"]):
        raise ValueError("Different exhaustive tree")


def check_attempts(row):
    attempts = row["attempts"]
    names = [name for name, _, _ in attempts]
    if not names or names != list(PROFILES)[: len(names)]:
        raise ValueError("Wrong profile order")
    if not row["actions"] and len(names) < len(PROFILES):
        raise ValueError("Incomplete search")
    if any(nodes < 1 or not 1 <= turn <= 16 for _, nodes, turn in attempts):
        raise ValueError("Invalid search budget")
    return names


def hp_band(hp):
    if hp <= 0:
        raise ValueError("Expected a live Heart entrance")
    if hp < 20:
        return "1-19"
    if hp < 40:
        return "20-39"
    if hp < 60:
        return "40-59"
    return "60+"


def verify(root):
    study.setup()
    prior = initial_catalog()
    catalogued = bounds_catalog(root)
    trees = records(root / "trees.jsonl.gz")
    paths = records(root / "paths.jsonl.gz")
    counts = defaultdict(Counter)
    trials = Counter()
    additions = Counter()
    verified = set()
    forced = []
    for panel, source in sources():
        seed = source["seed"]
        entry = study.entrance(source)
        hp = int(entry.observation()["scalars"][0, study.s["hp"]])
        if seed in prior:
            status = "previous"
        else:
            tree = trees.pop(seed)
            if tree["panel"] != panel or tree["hp"] != hp:
                raise ValueError("Different tree entrance")
            status = tree["status"]
            if (status == "win") != bool(tree["actions"]) or not 0 <= tree["nodes"] <= tree[
                "budget"
            ]:
                raise ValueError("Inconsistent tree result")
            if status == "open":
                row = paths.pop(seed)
                if row["panel"] != panel:
                    raise ValueError("Different alternate entrance")
                names = check_attempts(row)
                trials.update(names)
                if row["actions"]:
                    additions[names[-1]] += 1
                    status = "paths"
            elif status == "death":
                certify(entry, tree, study.s["obs_overflow"])
                forced.append(seed)
            elif status == "win":
                status = "trees"
            else:
                raise ValueError("Invalid status")
            if status in ("trees", "paths"):
                if not replay(study.game, entry, catalogued[seed][status], status)[0]:
                    raise ValueError("Invalid archived victory")
                verified.add(seed)
        for key in ("all", panel, hp_band(hp)):
            counts[key][status] += 1
            counts[key]["total"] += 1
            if status in ("trees", "paths", "previous"):
                counts[key]["wins"] += 1
    if trees or paths or set(catalogued) != set(prior) | verified or counts["all"]["total"] != 676:
        raise ValueError("Missing or extra records")
    return {
        "groups": dict(counts),
        "attempts": trials,
        "new_by_first_success": additions,
        "forced_deaths": forced,
        "additional_wins": sorted(verified, key=int),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = verify(args.root)
    if args.root == DATA and report != json.loads(
        (DATA / "bounds.json").read_text(encoding="utf8")
    ):
        raise ValueError("Different archived report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
