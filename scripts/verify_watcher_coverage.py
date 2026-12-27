"""Replay public coverage variants and count distinct Heart fights with a winning line."""

import argparse
import json
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, paired, records, replay
from scripts.watcher_coverage import sources

MODES = ("carry", "both", "wide")


def original_stats(primary, row, seed):
    # The primary continuation reused its opening. Count those nodes only once.
    stats = row["stats"]["continued"]
    nodes = stats["nodes"]
    if seed in primary and stats["hp4"] is not None:
        nodes += primary[seed]["stats"]["policy"]["nodes"]
    return stats["win"], nodes


def summarize(keys, wins, nodes, dev, prior):
    baseline = wins["continued"] & keys
    reference = sum(nodes["continued"][s] for s in keys)
    report = {
        "n": len(keys),
        "continued": len(baseline),
        "reference_nodes": reference,
        "prior": len(prior & keys),
    }
    for mode in MODES:
        current = wins[mode] & keys
        total = sum(nodes[mode][s] for s in keys)
        report[mode] = {
            **paired(baseline, current),
            "rescued_of_13": len(dev & current),
            "nodes": total,
            "node_ratio": round(total / reference, 4),
        }
    combined = (prior | set.union(*(wins[name] for name in MODES))) & keys
    report["including_public_variants"] = len(combined)
    report["expanded_only"] = len(wins["expanded"] & keys)
    report["any"] = len(combined | (wins["expanded"] & keys))
    report["new"] = sorted((combined | (wins["expanded"] & keys)) - prior, key=int)
    return report


def verify(root):
    study.setup()
    original = json.loads((DATA / "report.json").read_text(encoding="utf8"))
    groups = {
        "primary": records(DATA / "continued.jsonl.gz"),
        "repeat": records(DATA / "repeat.jsonl.gz"),
    }
    primary = records(DATA / "rows.jsonl.gz")
    prior = {r["seed"] for name in groups for r in original[name]["examples"]}
    dev = {
        r["seed"]
        for r in original["primary"]["examples"]
        if r["hp"] >= 60 and "continued" not in r["won"]
    }
    results = {mode: records(root / (mode + ".jsonl.gz")) for mode in (*MODES, "expanded")}
    wins = {k: set() for k in ("continued", *results)}
    nodes = {k: {} for k in wins}
    for name, source in sources():
        seed = source["seed"]
        game = study.game
        entry = study.entrance(source)
        victory, cost = original_stats(primary, groups[name][seed], seed)
        nodes["continued"][seed] = cost
        if victory:
            wins["continued"].add(seed)
        for mode in MODES:
            row = results[mode].pop(seed)
            if (row["panel"], row["mode"]) != (name, mode):
                raise ValueError("Wrong archive or variant")
            nodes[mode][seed] = row["stats"]["nodes"]
            if replay(game, entry, row["moves"], mode, row["stats"])[0]:
                wins[mode].add(seed)
        extended = results["expanded"].pop(seed)
        if extended["invalid"]:
            raise ValueError("Invalid simulated transitions")
        if extended["actions"]:
            if (
                not replay(game, entry, extended["actions"], "expanded")[0]
                or game.result(0)["hp"] != extended["hp"]
            ):
                raise ValueError("Expanded witness mismatch")
            wins["expanded"].add(seed)
    if any(results.values()) or len(nodes["continued"]) != 676:
        raise ValueError("Wrong number of entrances")
    panels = {name: set(rows) for name, rows in groups.items()}
    panels["all"] = set(nodes["continued"])
    return {k: summarize(v, wins, nodes, dev, prior) for k, v in panels.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = verify(args.root)
    if args.root == DATA and report != json.loads(
        (DATA / "coverage.json").read_text(encoding="utf8")
    ):
        raise ValueError("Coverage report changed")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
