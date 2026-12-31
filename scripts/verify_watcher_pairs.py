"""Verify coverage and terminal outcomes of all ordered pairs of Watcher changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_fresh import PLAN
from scripts.watcher_pairs import cases


def options(episode, chosen):
    """Check the entire mask at the current decision, including optional selections."""
    obs = episode.observation()
    mask = obs["mask"][0]
    if (
        obs["scalars"][0, study.s["obs_overflow"]]
        or type(chosen) is not int
        or not 0 <= chosen < len(mask)
        or not mask[chosen]
    ):
        raise ValueError("Illegal action or incomplete observation")
    return np.flatnonzero(mask), int(obs["monsters"][0, 0, study.enemy_hp])


def terminal(episode, win):
    if episode.truncated or episode.terminal != ("VICTORY" if win else "DEATH"):
        raise ValueError("Incorrect terminal outcome")


def check_tail(episode, done, moves, win, recompute):
    if type(win) is not int or win not in (0, 1) or not isinstance(moves, list):
        raise ValueError("Invalid second change")
    if recompute and not done:
        actual, _ = study.play(episode.copy(), public=True, later=True)
        if actual != moves:
            raise ValueError("Different public continuation after second change")
    low = 800
    for action in moves:
        if done:
            raise ValueError("Play after termination")
        _, boss = options(episode, action)
        low = min(low, boss)
        done = episode.step(action)
    if not done:
        raise ValueError("Unfinished continuation")
    terminal(episode, win)
    return 0 if win else low


def check_replies(episode, done, first, group, recompute):
    if (group["step"], group["action"]) != (first["step"], first["action"]):
        raise ValueError("Wrong first change")
    replies = group["replies"]
    if first["win"] or not isinstance(first["tail"], list) or not isinstance(replies, list):
        raise ValueError("Expected a recorded single-change loss")
    if not done and (recompute or any(item[2] for item in replies)):
        actual, _ = study.play(episode.copy(), public=True, later=True)
        if actual != first["tail"]:
            raise ValueError("Different public continuation after first change")
    position = 0
    wins = []
    single = double = 800
    best = None
    for step, move in enumerate(first["tail"], start=first["step"] + 1):
        if done:
            raise ValueError("Play after single-change termination")
        legal, boss = options(episode, move)
        single = min(single, boss)
        for other in legal:
            if move == other:
                continue
            if position == len(replies):
                raise ValueError("Missing second change")
            at, action, win, tail = replies[position]
            if type(at) is not int or type(action) is not int or (at, action) != (step, other):
                raise ValueError("Wrong or reordered second change")
            candidate = episode.copy()
            low = check_tail(candidate, candidate.step(action), tail, win, recompute or win)
            if low < double:
                double = low
                best = [first["step"], first["action"], at, action]
            if win:
                wins.append([first["step"], first["action"], at, action])
            position += 1
        done = episode.step(move)
    if position != len(replies) or not done:
        raise ValueError("Unexpected second change or incomplete single-change replay")
    terminal(episode, False)
    return wins, single, double, best


def verify_case(case, row, *, recompute=False):
    if (row["seed"], row["panel"], row["stage"]) != (case.seed, case.panel, case.stage):
        raise ValueError("Different pair study entrance")
    ep = study.entrance(case.source)
    if recompute or any(r[2] for group in row["changes"] for r in group["replies"]):
        actual, _ = study.play(ep.copy(), public=True, later=True)
        if actual != case.played:
            raise ValueError("Different public policy")
    groups = row["changes"]
    if len(groups) != len(case.singles):
        raise ValueError("Different number of first changes")
    index = pairs = 0
    wins = []
    original = single = double = 800
    best = None
    for step, move in enumerate(case.played, start=1):
        legal, boss = options(ep, move)
        original = min(original, boss)
        for action in legal:
            if move == action:
                continue
            if index == len(groups):
                raise ValueError("Missing first change")
            first = case.singles[index]
            if (first["step"], first["action"]) != (step, action):
                raise ValueError("Incomplete single-change study")
            branch = ep.copy()
            done = branch.step(int(action))
            successes, one, two, changes = check_replies(
                branch, done, first, groups[index], recompute
            )
            wins.extend(successes)
            single = min(single, one)
            if two < double:
                double, best = two, changes
            pairs += len(groups[index]["replies"])
            index += 1
        if bool(ep.step(move)) != (step == len(case.played)):
            raise ValueError("Incorrect original termination")
    if index != len(groups):
        raise ValueError("Extra first change")
    terminal(ep, False)
    # At most N overrides. A loss contributes only HP at a live decision, never after death.
    single = min(original, single)
    return {
        "seed": case.seed,
        "panel": case.panel,
        "stage": case.stage,
        "first": index,
        "pairs": pairs,
        "wins": wins,
        "min_heart": {"original": original, "one": single, "two": min(single, double)},
        "improving_pair": best if double < single else None,
    }


def verify(root, fresh=False, *, seed=None, recompute=False):
    if seed is not None and not (seed.isascii() and seed.isdecimal()):
        raise ValueError("Expected a decimal seed")
    subset = root / f"pairs-{seed}.jsonl.gz"
    rows = records(subset if seed is not None and subset.is_file() else root / "pairs.jsonl.gz")
    results = []
    totals = Counter()
    study.setup()
    for case in cases(fresh):
        if seed is not None and seed != case.seed:
            continue
        result = verify_case(case, rows.pop(case.seed), recompute=recompute)
        if seed is not None:
            return result
        results.append(result)
        totals["cases"] += 1
        totals["first"] += result["first"]
        totals["pairs"] += result["pairs"]
        totals["wins"] += len(result["wins"])
        totals["rescued"] += bool(result["wins"])
    if seed is not None or rows:
        raise ValueError("Unexpected pair study seed")
    return {"totals": totals, "cases": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--recompute", action="store_true", help="Recompute even losing public decisions"
    )
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    original = PLAN.parent if args.fresh else DATA
    root = args.root or original
    report = verify(root, args.fresh, seed=args.seed, recompute=args.recompute)
    if (
        root == original
        and args.seed is None
        and report != json.loads((root / "pairs.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different pair report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
