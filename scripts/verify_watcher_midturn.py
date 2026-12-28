"""Verify mid-turn victories and the exact losing subtrees of saved Watcher prefixes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import certify, hp_band
from scripts.verify_watcher_late import check_stats
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN
from scripts.watcher_midturn import BUDGET, jobs, positions, rebuild, solve


def check_tree(states, path, closed, edge, *, enumerate_deaths):
    """A dead subtree with a nonempty prefix never closes the original entrance."""
    start = len(path)
    spent = 0
    if closed is not None:
        stop = closed["prefix"]
        if (
            closed["status"] != "death"
            or closed["actions"]
            or "reason" in closed
            or type(stop) is not int
            or not 1 <= stop <= len(path)
            or not 1 <= closed["leaves"] <= closed["nodes"] <= BUDGET
            or not max(1, len(path) - stop + 1) <= closed["depth"] <= closed["nodes"]
        ):
            raise ValueError("Invalid losing prefix")
        if enumerate_deaths:
            certify(states[stop], closed, study.s["obs_overflow"])
        start = stop - 1
        spent = closed["nodes"] + 1
    if (
        not edge
        or edge["prefix"] != start
        or edge["status"] not in ("win", "open")
        or bool(edge["actions"]) != (edge["status"] == "win")
        or edge.get("reason") != ("budget" if edge["status"] == "open" else None)
        or not 0 <= edge["leaves"] <= edge["nodes"] <= max(0, BUDGET - spent)
        or not len(edge["actions"]) <= edge["depth"] <= edge["nodes"]
    ):
        raise ValueError("Invalid parent search")
    return start


def check_attempts(states, path, edge, attempts, actions):
    start = edge["prefix"]
    if edge["actions"]:
        if attempts or actions != path[:start] + edge["actions"]:
            raise ValueError("Invalid enumerated win")
        fork = start
    else:
        possible = list(positions(states, path, start))
        if not 0 < len(attempts) <= len(possible) or (
            not actions and len(attempts) != len(possible)
        ):
            raise ValueError("Incomplete branch searches")
        for j, (i, turn, nodes, last, low) in enumerate(attempts):
            if (
                i != possible[j]
                or turn != int(states[i].observation()["scalars"][0, study.s["turn"]])
                or last < turn
            ):
                raise ValueError("Wrong fork position")
            check_stats([nodes, last, low])
        fork = attempts[-1][0]
    if actions and (
        len(actions) <= fork
        or actions[:fork] != path[:fork]
        or (fork < len(path) and actions[fork] == path[fork])
    ):
        raise ValueError("Wrong winning fork")


def check(job, row, *, enumerate_deaths=True, recompute=False):
    panel, source, info, updates, low = job
    entry = study.entrance(source)
    path, states = rebuild(entry, info, updates, low)
    if (row["panel"], row["seed"], row["path"], row["low"]) != (
        panel,
        source["seed"],
        path,
        low,
    ) or "status" in row:
        raise ValueError("Wrong mid-turn entrance")
    check_tree(states, path, row["closed"], row["edge"], enumerate_deaths=enumerate_deaths)
    moves = row["actions"]
    check_attempts(states, path, row["edge"], row["attempts"], moves)
    if moves:
        if not replay(study.game, entry, moves, "midturn")[0]:
            raise ValueError("Invalid victory")
        if recompute and solve(job) != row:
            raise ValueError("Different winning search")
    return int(entry.observation()["scalars"][0, study.s["hp"]])


def verify(root, fresh=False, *, seed=None, recompute=False, enumerate_deaths=True):
    prior = PLAN.parent if fresh else DATA
    groups = json.loads((prior / "revisit.json").read_text(encoding="utf8"))["groups"]
    rows = records(root / "midturn.jsonl.gz")
    study.setup()
    totals = Counter()
    rewind = Counter()
    bands = {k: Counter() for k in ("1-100", "101-200", "201-300")}
    wins = []
    for job in jobs(fresh):
        panel, source, _, _, low = job
        key = source["seed"]
        row = rows.pop(key)
        if seed is not None and seed != key:
            continue
        hp = check(job, row, enumerate_deaths=enumerate_deaths, recompute=recompute)
        if seed is not None:
            return row
        if row["closed"]:
            # The action that enters the losing subtree also needs to be undone.
            rewind[len(row["path"]) - row["closed"]["prefix"] + 1] += 1
        band = bands["1-100" if low <= 100 else "101-200" if low <= 200 else "201-300"]
        for counts in (totals, band):
            counts["starts"] += 1
            counts["wins"] += bool(row["actions"])
            counts["attempts"] += len(row["attempts"])
            counts["beam_nodes"] += sum(t[2] for t in row["attempts"])
            if row["closed"]:
                counts["prefixes"] += 1
                counts["nodes"] += row["closed"]["nodes"]
                counts["deaths"] += row["closed"]["leaves"]
        if row["actions"]:
            wins.append(key)
            for name in ["all", hp_band(hp)] if fresh else ["all", panel, hp_band(hp)]:
                group = groups[name]
                group["open"] -= 1
                field = "win" if fresh else "wins"
                group[field] = group.get(field, 0) + 1
    if rows or seed is not None:
        raise ValueError("Different mid-turn seeds")
    return {
        "groups": groups,
        "total": totals,
        "by_heart_hp": bands,
        "rewind_lower_bound": {str(k): v for k, v in sorted(rewind.items())},
        "new": wins,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--recompute", action="store_true", help="Repeat successful searches")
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
        and report != json.loads((root / "midturn.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Wrong mid-turn report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
