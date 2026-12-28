"""Verify single changes to fresh Watcher losses and inspect the public search at each rescue."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_forks import validate
from scripts.verify_watcher_lines import replay
from scripts.watcher_forks import search
from scripts.watcher_fresh import PLAN
from scripts.watcher_fresh_single import jobs, join
from stsbot.a20.review import restore
from stsbot.a20.tactics import VERB


def coverage(entry, played, rows):
    """Compare the complete set of decision/action pairs against the original masks."""
    branch = entry.copy()
    expected = set()
    for step, action in enumerate(played, 1):
        legal = set(np.flatnonzero(branch.observation()["mask"][0]))
        legal.remove(action)
        expected.update((step, int(a)) for a in legal)
        if bool(branch.step(action)) != (step == len(played)):
            raise ValueError("Unexpected terminal decision")
    actual = {(r["step"], r["action"]) for r in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError("Missing, extra or duplicate alternative")


def ranks(entry, played, winners):
    """Evaluate each winning alternative at the real public prefix, before overriding it."""
    branch = entry.copy()
    by_step = {}
    for winner in winners:
        by_step.setdefault(winner["step"], []).append(winner)
    for step, action in enumerate(played, 1):
        if step in by_step:
            restore(study.game, branch)
            beam, picked = search(by_step[step][0]["turn"])
            if picked != action:
                raise ValueError("Different original decision")
            for winner in by_step[step]:
                choice = winner["action"]
                if choice not in beam.legal:
                    winner["rank"] = None
                    winner["samples"] = []
                else:
                    result = beam.results(choice)
                    winner["rank"] = result["rank"]
                    winner["samples"] = result["status"]
        branch.step(action)


def verify_one(work, *, all_tails=False):
    job, record, reinfer = work
    source, played, group, reuse = job
    rows = join(job, record)
    entry = study.entrance(source)
    if replay(study.game, entry, played, "continued")[0]:
        raise ValueError("Expected an original loss")
    if (reinfer or all_tails) and study.play(entry, public=True, later=True)[0] != played:
        raise ValueError("Different original play")
    coverage(entry, played, rows)
    winners = []
    for row in rows:
        validate(entry, played, row, all_tails or (reinfer and row["win"]))
        result = study.game.result(0)
        if row["win"]:
            winner = {k: row[k] for k in ("step", "turn", "action", "prior", "alternative")}
            winner["hp"] = result["hp"]
            winner["steps"] = row["step"] + len(row["tail"])
            winner["first_handoff"] = (row["step"] - 1, row["action"]) in reuse
            winners.append(winner)
        elif result["outcome"] != "DEATH":
            raise ValueError("Unexpected terminal outcome")
    ranks(entry, played, winners)
    return {
        "seed": source["seed"],
        "group": group,
        "hp": int(entry.observation()["scalars"][0, study.s["hp"]]),
        "legal": len(rows),
        "winners": winners,
    }


def counts(cases):
    winners = [r for case in cases for r in case["winners"]]
    turns = [{r["turn"] for r in case["winners"]} for case in cases]
    return {
        "cases": len(cases),
        "legal": sum(c["legal"] for c in cases),
        "winning_actions": len(winners),
        "by_verb": dict(sorted(Counter(str(VERB[w["action"]]) for w in winners).items())),
        "winning_decisions": sum(len({r["step"] for r in c["winners"]}) for c in cases),
        "rescued": sum(bool(ts) for ts in turns),
        "first_handoff": sum(r["first_handoff"] for r in winners),
        "first_move": sum(any(r["step"] == 1 for r in c["winners"]) for c in cases),
        "turn_one": sum(1 in ts for ts in turns),
        "through_three": sum(bool(ts) and min(ts) <= 3 for ts in turns),
        "after_three": sum(bool(ts) and max(ts) > 3 for ts in turns),
        "only_after_three": sum(bool(ts) and min(ts) > 3 for ts in turns),
        "live": sum("live" in r["samples"] for r in winners),
        "unscored": sum(r["samples"] == ["missing"] * 3 for r in winners),
        "all_losses": sum(r["samples"] == ["loss_only"] * 3 for r in winners),
        "rescued_with_live": sum(any("live" in r["samples"] for r in c["winners"]) for c in cases),
        "rescued_with_live_top_two": sum(
            any("live" in r["samples"] and r["rank"] <= 2 for r in c["winners"]) for c in cases
        ),
        "ranks": dict(sorted(Counter(str(r["rank"]) for r in winners).items())),
    }


def change_bounds(cases, handoffs):
    """Bound the minimum deviations from continued on the original all-policy misses."""
    guides = {r["seed"]: len(r["attempts"]) for r in handoffs}
    bounds = {}
    for case in cases:
        if case["group"] != "retrospective":
            continue
        seed = case["seed"]
        old = guides.pop(seed)
        if old < 1 or (old == 1) != any(r["first_handoff"] for r in case["winners"]):
            raise ValueError("First handoff result changed")
        # Every one-change win must first leave the original losing trajectory.
        # If no such action worked, the saved guide still gives an upper bound.
        bounds[seed] = [1, 1] if case["winners"] else [2, old]
    if guides:
        raise ValueError("Missing single-change results")
    return bounds


def summarize(cases, root=PLAN.parent):
    groups = {
        group: counts([c for c in cases if c["group"] == group])
        for group in ("public", "retrospective", "open")
    }
    bounds = change_bounds(cases, read_rows(root / "handoff.jsonl.gz"))
    return {"total": counts(cases), "groups": groups, "changes": bounds, "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PLAN.parent)
    p.add_argument("--input", type=Path, help="Check a freshly generated single.jsonl.gz")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reinfer", action="store_true", help="Recompute original and winning play")
    p.add_argument(
        "--reinfer-all",
        action="store_true",
        help="Also recompute the policy on every losing alternative (expensive)",
    )
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    selected = list(jobs(args.root))
    source = read_rows(args.input or args.root / "single.jsonl.gz")
    work = [
        (job, record, args.reinfer)
        for job, record in zip(selected, source, strict=True)
        if args.seed is None or job[0]["seed"] == args.seed
    ]
    check = partial(verify_one, all_tails=args.reinfer_all)
    if args.seed is not None:
        if len(work) != 1:
            p.error("Seed outside the single-change study")
        study.setup()
        print(json.dumps(check(work[0]), indent=2))
        return
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        report = summarize(list(pool.map(check, work)), args.root)
    if (
        args.input is None
        and args.root == PLAN.parent
        and report != json.loads((args.root / "single.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different single-change report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["total"], indent=2))


if __name__ == "__main__":
    main()
