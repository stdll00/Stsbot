"""Inspect archived Watcher Heart fights and replay known winning lines."""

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
    add_interventions(wins, continued, DATA / "interventions.jsonl.gz")
    return dict(wins)


def add_interventions(wins, continued, path):
    for row in read_rows(path):
        if row["win"]:
            seed, step, action = row["seed"], row["step"], row["action"]
            key = f"step-{step}-{action}"
            if seed not in wins or key in wins[seed]:
                raise ValueError("Unexpected single-decision witness")
            wins[seed][key] = [*continued[seed][: step - 1], action, *row["tail"]]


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


def frontier_catalog(root=DATA):
    return add_witnesses(bounds_catalog(root), root, ("frontier",))


def restart_catalog(root=DATA):
    return add_witnesses(frontier_catalog(root), root, ("restarts",))


def with_interventions(wins, path):
    continued = {
        row["seed"]: row["continued"]
        for group in ("continued", "repeat")
        for row in read_rows(DATA / (group + ".jsonl.gz"))
    }
    add_interventions(wins, continued, path)
    return wins


def closing_catalog(root=DATA):
    wins = add_witnesses(restart_catalog(root), root, ("closing",))
    return with_interventions(wins, root / "frontier-interventions.jsonl.gz")


def enumerated_catalog(root=DATA):
    return add_witnesses(closing_catalog(root), root, ("enumerated",))


def hand_catalog(root=DATA):
    return add_witnesses(enumerated_catalog(root), root, ("hand-value",))


def late_catalog(root=DATA):
    return add_witnesses(hand_catalog(root), root, ("late",))


def revisit_catalog(root=DATA):
    return add_witnesses(late_catalog(root), root, ("revisit",))


def midturn_catalog(root=DATA):
    return add_witnesses(revisit_catalog(root), root, ("midturn",))


def guided_catalog(root=DATA):
    wins = add_witnesses(midturn_catalog(root), root, ("guided",))
    return with_interventions(wins, root / "guided-interventions.jsonl.gz")


def resources_catalog(root=DATA):
    wins = add_witnesses(guided_catalog(root), root, ("resources",))
    return with_interventions(wins, root / "resources-interventions.jsonl.gz")


def add_wide_resources(wins, root):
    wins = add_witnesses(wins, root, ("resources-wide",))
    return with_interventions(wins, root / "resources-wide-interventions.jsonl.gz")


def catalog(root=DATA):
    return add_wide_resources(resources_catalog(root), root)


def include_fresh_search(panel, root, method):
    """Allow other studies on the same frozen panel to add methods for the same seed."""
    entries, wins, states = panel
    for seed, row in records(root / f"{method}.jsonl.gz").items():
        if row["panel"] != "fresh" or seed not in entries or states[seed] == "death":
            raise ValueError("Wrong search entrance")
        if row.get("status") == "death":
            if seed in wins or row["actions"] or not row.get("by_last_decision"):
                raise ValueError("Inconsistent forced death")
            states[seed] = "death"
        elif row["actions"]:
            wins.setdefault(seed, {})[method] = row["actions"]
            states[seed] = "win"
    return entries, wins, states


def statuses(wins, *, include_revisit=True):
    """Only an exhausted all-death tree is evidence of a forced loss."""
    trees = records(DATA / "trees.jsonl.gz")
    last = records(DATA / "restarts.jsonl.gz")
    extra = records(DATA / "enumerated.jsonl.gz")
    if include_revisit:
        revisited = {
            s: row for s, row in records(DATA / "revisit.jsonl.gz").items() if "status" in row
        }
        if extra.keys() & revisited.keys():
            raise ValueError("Overlapping exhaustive searches")
        extra.update(revisited)
    forced = {
        s for stage in (trees, extra) for s, row in stage.items() if row.get("status") == "death"
    }
    unresolved = {
        s for s, row in last.items() if not row["actions"] and s not in wins and s not in forced
    }
    result = {s: "win" for s in wins}
    result.update(dict.fromkeys(forced, "death"))
    result.update(dict.fromkeys(unresolved, "open"))
    if len(result) != 676 or len(wins) + len(forced) + len(unresolved) != len(result):
        raise ValueError("Incomplete or overlapping Watcher archive")
    return result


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
    witness = moves[start:] if name in ("baseline", "keyed") else paths[name]
    if not replay(game, entry, witness, name, show=True)[0]:
        raise ValueError("Expected a verified victory")


def resolution_panel(fresh=False):
    """Extend the resource search results, retaining every historical victory and forced loss."""
    from scripts.verify_watcher_resolution import cases

    if fresh:
        from scripts.watcher_fresh import PLAN
        from scripts.watcher_fresh_single import lookup

        root = PLAN.parent
        panel = lookup()
        for method in ("late", "revisit", "midturn", "guided", "resources"):
            panel = include_fresh_search(panel, root, method)
        entries, wins, states = panel
    else:
        root = DATA
        entries = None
        wins = resources_catalog()
        states = statuses(wins)
    rows = records(root / "resolution.jsonl.gz")
    if rows.keys() != {key for key, status in states.items() if status == "open"}:
        raise ValueError("Different unresolved cohort")
    for _, row, result in cases(rows, fresh):
        key = row["seed"]
        if result == "win":
            wins[key] = {"resolution": row["tree"]["actions"]}
        if result in ("win", "death"):
            states[key] = result
    return entries, wins, states


def current_panel(fresh=False):
    """Only unresolved battles can gain a first win after the larger trees."""
    panel = resolution_panel(fresh)
    if fresh:
        from scripts.watcher_fresh import PLAN

        return include_fresh_search(panel, PLAN.parent, "resources-wide")
    entries, wins, states = panel
    prior = set(wins)
    add_wide_resources(wins, DATA)
    for seed in wins.keys() - prior:
        if states[seed] != "open":
            raise ValueError("Already resolved resource entrance")
        states[seed] = "win"
    return entries, wins, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", help="Select one decimal seed")
    parser.add_argument("--method", help="Pick a method listed next to the seed")
    parser.add_argument("--status", action="store_true", help="Report win, death or open")
    parser.add_argument("--fresh", action="store_true", help="Use the separate Neow evaluation")
    args = parser.parse_args()
    entries, wins, states = current_panel(args.fresh)
    if args.status or (args.seed and args.seed not in wins):
        if args.method:
            parser.error("--method requires a winning replay")
        if args.seed and args.seed not in states:
            parser.error("Unknown seed in this cohort")
        for seed in [args.seed] if args.seed else sorted(states, key=int):
            print(seed, states[seed])
        return
    if not args.seed:
        if args.method:
            parser.error("--method needs --seed")
        for seed in sorted(wins, key=int):
            print(seed, *wins[seed])
        return
    paths = wins[args.seed]
    if args.method and args.method not in paths:
        parser.error("Available methods: " + ", ".join(paths))
    source = (
        entries[args.seed]
        if entries is not None
        else next(row for _, row in sources() if row["seed"] == args.seed)
    )
    show(source, paths, args.method)


if __name__ == "__main__":
    main()
