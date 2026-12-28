"""Verify the references, retries and terminal replays in guided Watcher searches."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import certify, hp_band
from scripts.verify_watcher_late import check_stats
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_exhaust import explore
from scripts.watcher_fresh import PLAN
from scripts.watcher_guided import RETRY_HP, ROUNDS, jobs, solve, start_turn
from scripts.watcher_late import checkpoints
from scripts.watcher_midturn import path_states
from scripts.watcher_midturn_cap import capacity, quota_starts
from scripts.watcher_misses import first_difference


def check_prefix(path, offset, actions):
    if len(actions) <= offset or actions[:offset] != path[:offset]:
        raise ValueError("Changed the prefix before the starting turn")


def check_round(entry, path, low, row, indices, moves, *, start_for=start_turn):
    states = path_states(entry, path, low)
    turns, _, _, pivot = quota_starts(states)
    attempts = row["attempts"]
    if not 1 <= len(attempts) <= len(indices) or (not moves and len(attempts) != len(indices)):
        raise ValueError("Incomplete guided search")
    best = low
    best_start = None
    for i, trial in enumerate(attempts):
        index, start, offset, nodes, last, nearest = trial
        expected = start_for(pivot, indices[i])
        if (index, start, offset) != (indices[i], expected, turns[expected][0]) or last < start:
            raise ValueError("Different guided search schedule")
        check_stats([nodes, last, nearest])
        if moves and i + 1 == len(attempts):
            check_prefix(path, offset, moves)
        elif nearest < best:
            best = nearest
            best_start = offset
    if ("nearest" in row) != (best < low) or ("improved" in row) != (best < low):
        raise ValueError("Missing or unexpected improved path")
    if best_start is not None:
        if row["improved"] != best:
            raise ValueError("Wrong improvement")
        check_prefix(path, best_start, row["nearest"])
        path = row["nearest"]
        checkpoints(entry, path, best)
    return path, best


def check(job, row, *, recompute=False):
    panel, source, path, low = job
    if (row["seed"], row["panel"], row["low"]) != (source["seed"], panel, low):
        raise ValueError("Different guided entrance")
    rounds = row["rounds"]
    if not 1 <= len(rounds) <= len(ROUNDS) or "status" in row:
        raise ValueError("Invalid guided result")
    entry = study.entrance(source)
    moves = row["actions"]
    for i, trial in enumerate(rounds):
        last = i == len(rounds) - 1
        path, low = check_round(entry, path, low, trial, ROUNDS[i], moves if last else [])
        retry = i < len(RETRY_HP) and low <= RETRY_HP[i] and not (moves and last)
        if retry != (not last):
            raise ValueError("Different retry cohort")
    if moves:
        last_turn = rounds[-1]["attempts"][-1][4]
        if not replay(study.game, entry, moves, "guided", expected_turn=last_turn)[0]:
            raise ValueError("Not a Heart victory")
        if recompute and solve(job) != row:
            raise ValueError("Different winning search")
    return int(entry.observation()["scalars"][0, study.s["hp"]]), low


def suffix(job, row, after):
    """Check only the continuation of a verified near miss. Leave the entrance open."""
    _, source, path, low = job
    for part in row["rounds"]:
        if "nearest" in part:
            path, low = part["nearest"], part["improved"]
    if row["actions"] or not 1 <= after <= len(path):
        raise ValueError("Expected a nonempty prefix of an unresolved fight")
    entry = study.entrance(source)
    at = path_states(entry, path, low)[after]
    obs = at.observation()
    limit = 1 << 18
    tree = explore(study.game, at, budget=limit)
    if tree["status"] == "death":
        certify(at, tree, study.s["obs_overflow"])
    elif tree["status"] == "win":
        if not replay(study.game, entry, path[:after] + tree["actions"], "suffix")[0]:
            raise ValueError("Invalid continuation")
    elif tree["reason"] != "budget":
        raise ValueError("Invalid suffix tree")
    return {
        "seed": source["seed"],
        "after": after,
        "turn": int(obs["scalars"][0, study.s["turn"]]),
        "hp": int(obs["scalars"][0, study.s["hp"]]),
        "heart": int(obs["monsters"][0, 0, study.enemy_hp]),
        "capacity": int(capacity(obs)[0]),
        "budget": limit,
        "suffix": tree,
    }


def verify(root, fresh=False, *, seed=None, recompute=False, after=None):
    if after is not None and seed is None:
        raise ValueError("Select a seed before fixing its prefix")
    original = PLAN.parent if fresh else DATA
    groups = json.loads((original / "midturn.json").read_text(encoding="utf8"))["groups"]
    prior = records(original / "midturn.jsonl.gz")
    rows = records(root / "guided.jsonl.gz")
    counts = Counter()
    wins = []
    study.setup()
    for job in jobs(fresh):
        panel, source, path, low = job
        key = source["seed"]
        if seed is not None and seed != key:
            continue
        row = rows.pop(key)
        hp, best = check(job, row, recompute=recompute)
        if seed is not None:
            return row if after is None else suffix(job, row, after)
        counts["starts"] += 1
        counts["retries"] += len(row["rounds"]) > 1
        counts["tracked"] += len(row["rounds"]) > 2
        for part in row["rounds"]:
            counts["attempts"] += len(part["attempts"])
            counts["nodes"] += sum(t[3] for t in part["attempts"])
        if row["actions"]:
            step = first_difference(path, row["actions"]) + 1
            if step > prior[key]["closed"]["prefix"]:
                raise ValueError("Victory enters a proven losing suffix")
            wins.append({"seed": key, "step": step, "round": len(row["rounds"])})
            for label in ["all", hp_band(hp)] + ([] if fresh else [panel]):
                group = groups[label]
                group["open"] -= 1
                field = "win" if fresh else "wins"
                group[field] = group.get(field, 0) + 1
        elif best < low:
            counts["improved_open"] += 1
    if rows or seed is not None:
        raise ValueError("Unexpected guided seeds")
    return {"groups": groups, "counts": counts, "new": wins}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--recompute", action="store_true", help="Repeat successful searches")
    p.add_argument("--after", type=int, help="Fix N actions of a near miss selected with --seed")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    original = PLAN.parent if args.fresh else DATA
    root = args.root or original
    report = verify(root, args.fresh, seed=args.seed, recompute=args.recompute, after=args.after)
    if (
        root == original
        and args.seed is None
        and report != json.loads((root / "guided.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different guided summary")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
