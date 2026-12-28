"""Apply the two later archive studies to fresh openings that are still unresolved."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_frontier import check_attempts
from scripts.verify_watcher_lines import records, replay
from scripts.watcher_exhaust import solve
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_fresh_followup import lookup as prior_lookup
from scripts.watcher_frontier import search
from scripts.watcher_hand_value import TRIALS, HandFrontier
from scripts.watcher_proofs import budget, check, probe, save


def investigate(job):
    source, size = job
    cap = budget(size["estimate"])
    tree = solve(("fresh", source, cap)) if cap else None
    hand = None
    if not tree or tree["status"] == "open":
        result = search(("fresh", source), TRIALS, HandFrontier)
        hand = {"attempts": result["attempts"], "actions": result["actions"]}
    return {**size, "index": source["index"], "tree": tree, "hand": hand}


def classify(source, row):
    """The probe can only allocate a budget. Only a completed tree can establish a loss."""
    if (
        row["seed"] != source["seed"]
        or row["index"] != source["index"]
        or row["panel"] != "fresh"
        or not 1 <= row["probe_depth"] <= 31
    ):
        raise ValueError("Different remaining entrance")
    cap = budget(row["estimate"])
    tree, hand = row["tree"], row["hand"]
    if (tree is None) != (cap == 0):
        raise ValueError("Incorrect full tree selection")
    if tree is not None:
        status = tree["status"]
        if (
            tree["seed"] != source["seed"]
            or tree["panel"] != "fresh"
            or tree["budget"] != cap
            or not 0 < tree["nodes"] <= cap
            or not 0 <= tree["leaves"] < tree["nodes"]
            or status not in {"open", "death", "win"}
            or bool(tree["actions"]) != (status == "win")
            or tree.get("reason") != ("budget" if status == "open" else None)
        ):
            raise ValueError("Inconsistent full tree result")
        if status != "open":
            if hand is not None:
                raise ValueError("Unnecessary hand search")
            return "enumerated" if status == "win" else "death"
    if hand is None:
        raise ValueError("Missing hand search")
    check_attempts(hand, TRIALS)
    return "hand-value" if hand["actions"] else "open"


def lookup(root=PLAN.parent):
    entries, wins, states = prior_lookup(root)
    rows = records(root / "remaining.jsonl.gz")
    if rows.keys() != {s for s, status in states.items() if status == "open"}:
        raise ValueError("Incorrect remaining cohort")
    for seed, row in rows.items():
        result = classify(entries[seed], row)
        if result in ("death", "open"):
            states[seed] = result
        else:
            table = "tree" if result == "enumerated" else "hand"
            wins[seed] = {result: row[table]["actions"]}
            states[seed] = "win"
    return entries, wins, states


def verify_one(job):
    """Check deaths by copying single episodes rather than using the search pool."""
    source, row = job
    method = classify(source, row)
    if row["tree"] is not None:
        check((source, row["tree"]))
    if method == "hand-value":
        actions = row["hand"]["actions"]
        if not replay(study.game, study.entrance(source), actions, method)[0]:
            raise ValueError("Invalid hand victory")
    return source["seed"]


def summarize(root, entries, wins, states, rows):
    previous = json.loads((root / "followup.json").read_text(encoding="utf8"))
    if previous["unresolved"] != len(rows) or previous["heart_entrances"] != len(entries):
        raise ValueError("Different earlier report")
    trees = Counter()
    hands = Counter()
    new = {}
    for seed, row in rows.items():
        method = classify(entries[seed], row)
        if row["tree"] is not None:
            tree = row["tree"]
            trees["starts"] += 1
            trees["nodes"] += tree["nodes"]
            trees[tree["status"]] += 1
        if row["hand"] is not None:
            hands["starts"] += 1
            hands["nodes"] += sum(n for n, _ in row["hand"]["attempts"])
            hands["wins"] += int(method == "hand-value")
        if method != "open":
            new[seed] = method
    counts = Counter(states.values())
    if (
        previous["verified_wins"] + len(new) - trees["death"] != len(wins)
        or counts["win"] != len(wins)
        or previous["forced_deaths"] + trees["death"] != counts["death"]
        or counts["open"] != len(rows) - len(new)
    ):
        raise ValueError("Inconsistent cumulative results")
    battles = records(root / "battles.jsonl.gz")
    bands = {}
    for seed, status in states.items():
        group = bands.setdefault(hp_band(battles[seed]["hp"]), Counter())
        group["n"] += 1
        group[status] += 1
    return {
        "heart_entrances": len(entries),
        "probed": len(rows),
        "trees": trees,
        "hands": hands,
        "new": new,
        "verified_wins": len(wins),
        "forced_deaths": counts["death"],
        "unresolved": counts["open"],
        "by_hp": dict(sorted(bands.items())),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--run", action="store_true")
    p.add_argument("--seed", help="Verify one of the remaining fights")
    args = p.parse_args()
    if args.run and (args.output or args.seed):
        p.error("--seed and --output apply to verification")
    if args.seed and args.output:
        p.error("--output requires the full report")
    root = args.root or (ROOT if args.run else PLAN.parent)
    path = root / "remaining.jsonl.gz"
    if args.run:
        entries, _, states = prior_lookup(root)
        selected = [("fresh", entries[s]) for s, status in states.items() if status == "open"]
        with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
            sizes = list(pool.map(probe, selected))
            sizes.sort(key=lambda r: -budget(r["estimate"]))
            work = ((entries[size["seed"]], size) for size in sizes)
            save(path, pool.map(investigate, work))
        return
    entries, wins, states = lookup(root)
    rows = records(path)
    if args.seed:
        if args.seed not in rows:
            p.error("Seed outside the remaining searches")
        study.setup()
        verify_one((entries[args.seed], rows[args.seed]))
        print(args.seed, states[args.seed])
        return
    report = summarize(root, entries, wins, states, rows)
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        work = ((entries[s], row) for s, row in rows.items())
        for i, _ in enumerate(pool.map(verify_one, work), 1):
            if i % 10 == 0:
                print(i, flush=True)
    if root == PLAN.parent and report != json.loads(
        (root / "remaining.json").read_text(encoding="utf8")
    ):
        raise ValueError("Different cumulative report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
