"""List or replay known Watcher wins, including a single override and its public continuation."""

import argparse
import json
from collections import defaultdict

from sts_env import replay_episodes

from scripts.seed_audit import read_rows
from scripts.verify_watcher_coverage import MODES
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_archive import trace
from scripts.watcher_coverage import sources
from stsbot.a20.environment import Runs, config_for


def initial_catalog():
    """Freeze the 108 solved entrances before exhaustive and alternate searches."""
    wins = defaultdict(dict)
    report = json.loads((DATA / "report.json").read_text(encoding="utf8"))
    for panel in report.values():
        for row in panel["examples"]:
            if "baseline" in row["won"]:
                # This line includes earlier floors. Split it only after tracing the seed.
                wins[row["seed"]]["baseline"] = None
    continued = {}
    for path in ("rows", "continued", "repeat"):
        for seed, row in records(DATA / (path + ".jsonl.gz")).items():
            for key, stats in row["stats"].items():
                if stats["win"]:
                    wins[seed][key] = row[key]
            if "continued" in row:
                continued[seed] = row["continued"]
    for mode in MODES:
        for seed, row in records(DATA / (mode + ".jsonl.gz")).items():
            if row["stats"]["win"]:
                wins[seed][mode] = row["moves"]
    for mode in ("extended", "expanded"):
        for seed, row in records(DATA / (mode + ".jsonl.gz")).items():
            if row["actions"]:
                wins[seed][mode] = row["actions"]
    for row in read_rows(DATA / "interventions.jsonl.gz"):
        if row["win"]:
            seed, step, action = row["seed"], row["step"], row["action"]
            key = f"step-{step}-{action}"
            wins[seed][key] = [*continued[seed][: step - 1], action, *row["tail"]]
    return dict(wins)


def add_witnesses(wins, root, methods):
    for method in methods:
        for seed, row in records(root / (method + ".jsonl.gz")).items():
            if row["actions"]:
                if seed in wins:
                    raise ValueError("A new witness duplicated a solved entrance")
                wins[seed] = {method: row["actions"]}
    return wins


def bounds_catalog(root=DATA):
    return add_witnesses(initial_catalog(), root, ("trees", "paths"))


def catalog(root=DATA):
    return add_witnesses(bounds_catalog(root), root, ("frontier",))


def show(source, paths, method):
    game = Runs(1, 0, character="watcher")
    seed = int(source["seed"])
    moves = source["baseline"]
    start, hp, _ = trace(game.schema, seed, moves)
    (entry,), _ = replay_episodes(
        config_for("watcher"), [seed], moves, [0, len(moves)], [start], num_threads=1
    )
    name = method or next(iter(paths))
    print(f"{seed}  HP {hp}  {name}  [{', '.join(paths)}]")
    witness = moves[start:] if name == "baseline" else paths[name]
    if not replay(game, entry, witness, name, show=True)[0]:
        raise ValueError("Expected a verified victory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", help="Show a winning sequence for this decimal seed")
    parser.add_argument("--method", help="Pick a method listed next to the seed")
    args = parser.parse_args()
    wins = catalog()
    if not args.seed:
        if args.method:
            parser.error("--method needs --seed")
        for seed in sorted(wins, key=int):
            print(seed, *wins[seed])
        return
    paths = wins.get(args.seed)
    if not paths:
        parser.error("No win has been recorded for this seed")
    if args.method and args.method not in paths:
        parser.error("Available methods: " + ", ".join(paths))
    source = next(row for _, row in sources() if row["seed"] == args.seed)
    show(source, paths, args.method)


if __name__ == "__main__":
    main()
