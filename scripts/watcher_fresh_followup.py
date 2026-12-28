"""Search only the open fresh fights, leaving the fixed comparison and its report intact."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_frontier import check_attempts
from scripts.verify_watcher_lines import records, replay
from scripts.watcher_fresh import PLAN, ROOT, save
from scripts.watcher_fresh_battles import cohort, load_plan, score, score_blocks
from scripts.watcher_frontier import CLOSING, RESTARTS, TRIALS, Closing, Frontier, search

PASSES = (
    ("frontier", TRIALS, Frontier),
    ("restarts", RESTARTS, Frontier),
    ("closing", CLOSING, Closing),
)


def unresolved(sources, battles):
    """Only the original comparison determines eligibility for extra work."""
    for source, result in zip(sources, battles, strict=True):
        if result["seed"] != source["seed"] or result["index"] != source["index"]:
            raise ValueError("Different comparison entrance")
        extra = result["offline"]
        if extra is not None and extra["status"] == "open":
            if (
                extra["actions"]
                or source["outcome"] == "VICTORY"
                or any(policy["stats"]["win"] for policy in result["public"].values())
            ):
                raise ValueError("Previously solved entrance labeled open")
            yield source


def investigate(source):
    attempts = {}
    last = 0
    for name, schedule, beam in PASSES:
        if name == "closing" and last < 5:
            break
        result = search(("fresh", source), schedule, beam)
        attempts[name] = result["attempts"]
        last = max(last, max(t for _, t in result["attempts"]))
        if result["actions"]:
            break
    return {
        "index": source["index"],
        "seed": source["seed"],
        "attempts": attempts,
        "actions": result["actions"],
    }


def validate(row):
    """A missed line is still open. Check every eligible stage through the first win."""
    attempts = row["attempts"]
    if not isinstance(row["actions"], list):
        raise TypeError("Missing action list")
    last = 0
    used = []
    for name, schedule, _ in PASSES:
        if name == "closing" and last < 5:
            break
        if name not in attempts:
            raise ValueError("Missing follow-up stage")
        used.append(name)
        won = len(used) == len(attempts) and bool(row["actions"])
        check_attempts(
            {"attempts": attempts[name], "actions": row["actions"] if won else []}, schedule
        )
        if won:
            break
        last = max(last, max(t for _, t in attempts[name]))
    if used != list(attempts):
        raise ValueError("Unexpected follow-up stage")
    return used[-1] if row["actions"] else None


def inputs(root, plan):
    return unresolved(cohort(root / "runs.jsonl.gz", plan), read_rows(root / "battles.jsonl.gz"))


def lookup(root=PLAN.parent):
    """Join both searches for a seed lookup without changing either evaluation report."""
    entries = {}
    wins = {}
    states = {}
    extra = records(root / "followup.jsonl.gz")
    sources = cohort(root / "runs.jsonl.gz", load_plan())
    results = read_rows(root / "battles.jsonl.gz")
    for source, result in zip(sources, results, strict=True):
        seed = source["seed"]
        if (seed, source["index"]) != (result["seed"], result["index"]):
            raise ValueError("Different comparison entrance")
        entries[seed] = source
        paths = {}
        if source["outcome"] == "VICTORY":
            paths["keyed"] = None  # The full baseline is split only on replay.
        for name, policy in result["public"].items():
            if policy["stats"]["win"]:
                paths[name] = policy["moves"]
        search_result = result["offline"]
        if bool(paths) != (search_result is None):
            raise ValueError("Inconsistent retrospective search")
        if search_result is not None:
            if search_result["status"] == "win":
                name = "trees" if "tree" in search_result else search_result["attempts"][-1][0]
                paths[name] = search_result["actions"]
            elif search_result["status"] == "open":
                follow = extra.pop(seed, None)
                if follow is None or follow["index"] != source["index"]:
                    raise ValueError("Different follow-up entrance")
                method = validate(follow)
                if method:
                    paths[method] = follow["actions"]
            elif search_result["status"] != "death":
                raise ValueError("Unknown retrospective status")
        if paths:
            wins[seed] = paths
            states[seed] = "win"
        else:
            states[seed] = search_result["status"]
    if extra:
        raise ValueError("Unexpected follow-up seed")
    return entries, wins, states


def verify(root, seed=None):
    prior = json.loads((root / "report.json").read_text(encoding="utf8"))
    sources = list(inputs(root, load_plan()))
    if len(sources) != prior["unresolved"]:
        raise ValueError("Different number of unresolved fights")
    study.setup()
    additions = []
    stages = {name: Counter() for name, _, _ in PASSES}
    for source, row in zip(sources, read_rows(root / "followup.jsonl.gz"), strict=True):
        if (source["seed"], source["index"]) != (row["seed"], row["index"]):
            raise ValueError("Incorrect follow-up seed")
        if seed and row["seed"] != seed:
            continue
        method = validate(row)
        for name, attempts in row["attempts"].items():
            stages[name]["starts"] += 1
            stages[name]["nodes"] += sum(n for n, _ in attempts)
        if method:
            entry = study.entrance(source)
            if not replay(study.game, entry, row["actions"], method, show=bool(seed))[0]:
                raise ValueError("Incorrect follow-up victory")
            stages[method]["wins"] += 1
            additions.append({"seed": row["seed"], "index": row["index"], "method": method})
        if seed:
            return {"seed": seed, "result": method or "open"}
    if seed:
        raise ValueError("Seed outside the follow-up")
    return {
        "heart_entrances": prior["heart_entrances"],
        "prior_wins": prior["verified_wins"],
        "additions": len(additions),
        "verified_wins": prior["verified_wins"] + len(additions),
        "forced_deaths": prior["forced_deaths"],
        "unresolved": prior["unresolved"] - len(additions),
        "stages": stages,
        "examples": additions,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--run", action="store_true")
    p.add_argument("--blocks", action="store_true")
    p.add_argument("--seed")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.blocks and not args.run:
        p.error("--blocks requires --run")
    if args.run:
        if args.seed or args.output:
            p.error("--seed and --output apply to verification")
        root = args.root or ROOT
        plan = load_plan()
        with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
            if args.blocks:
                score_blocks(root, plan, pool, followup=(unresolved, investigate))
            else:
                save(score(pool, list(inputs(root, plan)), investigate), root / "followup.jsonl.gz")
        return
    root = args.root or PLAN.parent
    report = verify(root, args.seed)
    if (
        root == PLAN.parent
        and not args.seed
        and report != json.loads((root / "followup.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different follow-up report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
