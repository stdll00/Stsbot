"""Check single-decision interventions and replay the public policies at the first fork."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_lines import DATA, replay
from scripts.watcher_forks import diagnose
from scripts.watcher_interventions import alternatives, frontier_cases
from scripts.watcher_misses import losses
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.review import describe, restore, snapshot


def validate(entry, played, row, reinfer):
    """Replay a full counterfactual run, including its initial prefix."""
    i = row["step"] - 1
    alt = row["action"]
    moves = [*played[:i], alt, *row["tail"]]
    game = study.game
    if replay(game, entry, moves, "one move")[0] != row["win"]:
        raise ValueError("Wrong intervention outcome")
    restore(game, entry)
    beam = HeartBeam(game, "deep")
    for j, move in enumerate(moves):
        obs = snapshot(game)
        state = obs["scalars"]
        turn = int(state[study.s["turn"]])
        if j == i and (turn, describe(obs, played[i]), describe(obs, move)) != (
            row["turn"],
            row["prior"],
            row["alternative"],
        ):
            raise ValueError("Mislabeled intervention")
        if reinfer:
            beam.turns = 4 - turn if turn <= 3 else 2
            choice = beam.choose()
            if choice is None:
                choice = study.pulse(obs, int(state[study.s["decision_kind"]]))
            if choice != (played[j] if j == i else move):
                raise ValueError(f"Unexpected policy difference at step {j + 1}")
        if bool(game.step([move])["terminated"][0]) != (j == len(moves) - 1):
            raise ValueError("Wrong terminal step")
    if game.env.pool_live or game.result(0)["heart_killed"] != row["win"]:
        raise ValueError("Invalid result")


def verify_case(job):
    case, rows, reinfer = job
    entry = study.entrance(case["source"])
    played = case["played"]
    expected = list(alternatives(entry, played))
    if (
        any(r["seed"] != case["seed"] for r in rows)
        or [(r["step"] - 1, r["action"]) for r in rows] != expected
    ):
        raise ValueError("Incomplete or reordered interventions")
    if reinfer and study.play(entry, public=True, later=True)[0] != played:
        raise ValueError("The original loss changed")
    won = []
    reuse = case.get("reuse", {})
    for row in rows:
        keep = bool(row["win"] or reuse)
        if row["win"] not in (0, 1) or keep != isinstance(row["tail"], list):
            raise ValueError("Inconsistent intervention outcome")
        key = row["step"] - 1, row["action"]
        if key in reuse and row["tail"] != reuse[key]:
            raise ValueError("Changed first handoff")
        if keep:
            validate(entry, played, row, reinfer and bool(row["win"]))
        if row["win"]:
            won.append((row["step"], row["action"]))
    differences = list(diagnose(case))
    return {
        "seed": case["seed"],
        "legal": len(expected),
        "wins": len(won),
        "turns": sorted({r["turn"] for r in rows if r["win"]}),
        "won_at_fork": sum((r["step"], r["alternative"]) in won for r in differences),
    }, differences


def summarize(cases, branches):
    report = {
        "legal": sum(r["legal"] for r in cases),
        "wins": sum(r["wins"] for r in cases),
        "rescued": sum(bool(r["wins"]) for r in cases),
        "forks": len(branches),
        "won_at_fork": sum(r["won_at_fork"] for r in cases),
        "picked_wide": sum(r.get("picked_wide", False) for r in branches),
        "picked_if_rescored": sum(r.get("picked_if_rescored", False) for r in branches),
    }
    for key in ("shared", "wide", "isolated"):
        states = [r[key]["status"] for r in branches if key in r]
        report[key] = {
            "samples": dict(Counter(s for row in states for s in row)),
            "live_in_at_least_one": sum("live" in row for row in states),
            "live_in_all": sum(set(row) == {"live"} for row in states),
        }
    report["cases"] = cases
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--frontier", action="store_true", help="Use the 37 new frontier wins")
    p.add_argument(
        "--reinfer",
        action="store_true",
        help="Recompute each original loss and every winning continuation from the entrance",
    )
    args = p.parse_args()
    study.setup()
    cases = list(frontier_cases(args.root) if args.frontier else losses(study.game.schema))
    prefix = "frontier-" if args.frontier else ""
    by_seed = {case["seed"]: [] for case in cases}
    for row in read_rows(args.root / (prefix + "interventions.jsonl.gz")):
        by_seed[row["seed"]].append(row)
    jobs = [(case, by_seed[case["seed"]], args.reinfer) for case in cases]
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        results, traces = zip(*pool.map(verify_case, jobs), strict=True)
    branches = [r for group in traces for r in group]
    report = summarize(list(results), branches)
    if args.frontier:
        report["branches"] = branches
    elif branches != json.loads((args.root / "forks.json").read_text(encoding="utf8")):
        raise ValueError("Search trace changed")
    expected = DATA / (prefix + "diagnosis.json")
    if args.root == DATA and report != json.loads(expected.read_text(encoding="utf8")):
        raise ValueError("Different diagnosis")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
