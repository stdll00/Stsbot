"""Verify complete victories and independently close only the recorded subtrees."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import certify, hp_band
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN
from scripts.watcher_late import BACK, LIMIT, THRESHOLD, TRIALS, checkpoints, jobs, solve


def check_stats(stats):
    nodes, last, nearest = stats
    if not (0 < nodes and 1 <= last <= 20 and 0 < nearest <= 800):
        raise ValueError("Invalid late search statistics")


def check_tails(turns, steps, moves):
    """Check the search schedule and enforce the exact prefix for the successful suffix."""
    pending = iter(steps)
    found = False
    for back in BACK:
        turn = max(turns) - back
        if found or turn not in turns:
            continue
        state, prefix = turns[turn]
        methods = {0: ("tree",), 1: ("tree", "beam")}.get(back, ("beam",))
        for method in methods:
            step = next(pending, None)
            if step is None or (step["back"], step["method"]) != (back, method):
                raise ValueError("Missing or reordered suffix search")
            status = step["status"]
            if method == "tree":
                if not 1 <= step["nodes"] <= LIMIT:
                    raise ValueError("Incorrect suffix budget")
                if status == "death":
                    certify(state, step, study.s["obs_overflow"])
                    break
                if status == "open" and step.get("reason") != "budget":
                    raise ValueError("Incomplete suffix traversal")
            else:
                check_stats(step["stats"])
                if step["stats"][1] < turn:
                    raise ValueError("Search ended before its checkpoint")
            if status == "win":
                if len(moves) <= len(prefix) or moves[: len(prefix)] != prefix:
                    raise ValueError("Changed the prefix of the winning suffix")
                found = True
                break
            if status != "open":
                raise ValueError("Unrecognized suffix outcome")
    if next(pending, None) is not None or bool(moves) != found:
        raise ValueError("Inconsistent suffix results")


def check_one(job, row, *, recompute=False):
    last, panel, source = job
    if (source["seed"], panel, last) != (row["seed"], row["panel"], row["prior_turn"]):
        raise ValueError("Wrong late search entrance")
    attempts, path = row["attempts"], row["checkpoint"]
    moves, tails = row["actions"], row["tails"]
    if not 1 <= len(attempts) <= len(TRIALS):
        raise ValueError("Wrong number of late searches")
    for stats in attempts:
        check_stats(stats)
    direct = bool(moves and not tails)
    if not direct and len(attempts) != len(TRIALS):
        raise ValueError("Incomplete first phase")
    nearest = min(r[2] for r in attempts)
    if bool(path) != bool(tails) or bool(path) != (not direct and nearest <= THRESHOLD):
        raise ValueError("Inconsistent checkpoint selection")
    entry = study.entrance(source)
    if path:
        turns = checkpoints(entry, path, nearest)
        check_tails(turns, tails, moves)
    if moves:
        if not replay(study.game, entry, moves, "late")[0]:
            raise ValueError("Expected a full victory")
        if recompute and solve(job) != row:
            raise ValueError("Different late victory search")
    return int(entry.observation()["scalars"][0, study.s["hp"]])


def search_counts(row):
    """Separate exact prefix closures from wins for the entire fight."""
    counts = Counter(
        starts=1,
        draw_nodes=sum(r[0] for r in row["attempts"]),
        revisited=int(bool(row["checkpoint"])),
    )
    for tail in row["tails"]:
        if tail["method"] == "tree":
            counts["tree_nodes"] += tail["nodes"]
            counts["closed_prefixes"] += tail["status"] == "death"
        else:
            counts["suffix_nodes"] += tail["stats"][0]
    if row["actions"]:
        counts["suffix_wins" if row["tails"] else "draw_wins"] += 1
    return counts


def band(last):
    return "1-3" if last <= 3 else "4-7" if last < 8 else "8+"


def verify(root, fresh=False, *, recompute=False, seed=None):
    original = PLAN.parent if fresh else DATA
    previous = "remaining.json" if fresh else "hand-value.json"
    prior = json.loads((original / previous).read_text(encoding="utf8"))
    groups = prior["by_hp"] if fresh else prior["groups"]
    if fresh:
        groups["all"] = {
            "n": prior["heart_entrances"],
            "win": prior["verified_wins"],
            "death": prior["forced_deaths"],
            "open": prior["unresolved"],
        }
    rows = records(root / "late.jsonl.gz")
    if len(rows) != groups["all"]["open"]:
        raise ValueError("Incomplete late search panel")
    totals = Counter()
    by_turn = {key: Counter() for key in ("1-3", "4-7", "8+")}
    new = []
    study.setup()
    for job in jobs(fresh):
        last, panel, source = job
        key = source["seed"]
        row = rows.pop(key)
        if seed and key != seed:
            continue
        hp = check_one(job, row, recompute=recompute)
        if seed:
            return row
        counts = search_counts(row)
        totals.update(counts)
        by_turn[band(last)].update(counts)
        if row["actions"]:
            new.append(key)
            for group in ["all", hp_band(hp)] if fresh else ["all", panel, hp_band(hp)]:
                groups[group]["open"] -= 1
                groups[group]["win" if fresh else "wins"] += 1
    if seed or rows:
        raise ValueError("Unexpected late search seed")
    return {"groups": groups, "search": dict(totals), "prior_turn": by_turn, "new": new}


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
    report = verify(root, args.fresh, recompute=args.recompute, seed=args.seed)
    if (
        root == original
        and not args.seed
        and report != json.loads((root / "late.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Wrong late search report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
