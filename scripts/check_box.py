"""Verify the Pandora's Box trial, or run one seed through both Watcher policies."""

import argparse
import json
import math
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import eval_seed

from scripts import check_power, check_stance, seed_audit
from scripts.check_power import read
from scripts.check_stance import HERO, Replay, boss_review, moves, summarize
from scripts.model_versions import check_versions, stance_release
from scripts.play_browser import parse_seed, play
from scripts.seed_pages import bundle_students
from stsbot.a20.box_plan import BoxPlan
from stsbot.a20.environment import Runs
from stsbot.a20.review import V
from stsbot.a20.tactics import SOURCE, VERB

ROOT = Path("experiments/box-v1.16")
ARMS = ("mild", "tight", "purge")
LATER_ARMS = ("tight", "balanced")
OPENING = (207, 210)


def eligible(seeds):
    """Find all Pandora swaps. Only inspect the relic after the shared Neow actions."""
    box = V["relic"].index("Pandora's Box")
    for start in range(0, len(seeds), 256):
        batch = seeds[start : start + 256]
        game = Runs(len(batch), 2026, batch, character=HERO)
        for action in OPENING:
            obs = game.observe()
            if (obs["scalars"][:, 0] != game.schema.code("decision_kind", "NEOW")).any() or not obs[
                "mask"
            ][:, action].all():
                raise ValueError("Invalid shared Neow decision")
            game.step(np.full(len(batch), action, dtype=np.int32))
        for i in np.flatnonzero(game.observe()["relics"][:, 0, 0] == box):
            yield start + int(i)


def select(dev):
    """Choose on the original 55 starts only, according to box/plan.json."""
    pool = {}
    for mode in ARMS:
        group = dev[mode]
        city, boss, elite, heart, wins = (group["floors"][str(f)][1] for f in (34, 50, 55, 56, 57))
        if city >= 17 and boss >= 8:
            pool[mode] = wins, heart, elite, boss, city, -group["meanSize"]["34"][1]
    return max(pool, key=pool.get) if pool else None


def summary(rows, mode):
    result = summarize(rows, mode)
    sides = (None, mode)
    sizes = {}
    for f in ("16", "34", "50", "56"):
        means = []
        for side in sides:
            values = [
                r["branches"].get(side, r)["sizes"][f]
                for r in rows
                if r["branches"].get(side, r)["floor"] >= int(f)
            ]
            means.append(sum(values) / len(values) if values else None)
        sizes[f] = means
    result["meanSize"] = sizes
    return result


def report(groups, mode):
    dev = {arm: summary(groups["fixed"], arm) for arm in ARMS}
    if select(dev) != mode:
        raise ValueError("Box arm did not follow the selection rule")
    return {"development": dev, **paired(groups["box1"], groups["box2"], mode)}


def paired(first, second, mode):
    rows = first + second
    hearts = []
    cycles = []
    for side in (None, mode):
        entries = (
            (r["seed"], moves(r, side)) for r in rows if r["branches"].get(side, r)["floor"] >= 56
        )
        evidence = []
        hearts.append(check_power.breakdown(HERO, entries, cycles=evidence))
        cycles.append(evidence)
    return {
        "cycles": cycles,
        "draws": [summary(g, mode) for g in (first, second)],
        "combined": summary(rows, mode),
        "bossReview": [boss_review(rows, side) for side in (None, mode)],
        "hearts": hearts,
    }


def records(plan, full, *, archive="trials"):
    seeds = {}
    if archive == "trials":
        fixed = [
            r
            for r in seed_audit.read_rows(check_stance.ROOT / "trials.jsonl.gz")
            if r["panel"] == "fixed"
        ]
        seeds["fixed"] = [int(r["seed"]) for r in fixed]
    for panel, master in plan["masters"].items():
        seeds[panel] = [int(eval_seed(master, i)) for i in range(plan["count"])]
    groups = {k: [] for k in seeds}
    replay = Replay()
    meta = {"v": V, "enums": replay.schema.enums}
    replay.rules = {k: BoxPlan(meta, VERB, SOURCE, k) for k in plan["arms"]}
    path = f"{archive}.jsonl.gz"
    for row in seed_audit.read_rows(ROOT / path):
        panel, index = row["panel"], row["index"]
        if seeds[panel][index] != int(row["seed"]) or tuple(row["actions"][:2]) != OPENING:
            raise ValueError("Incorrect Pandora opening")
        if panel == "fixed" and row["actions"] != moves(fixed[index], "setup"):
            raise ValueError("Box control differs from the original v1.15 run")
        allowed = (plan["mode"],) if panel != "fixed" and archive == "trials" else plan["arms"]
        for name, branch in row["branches"].items():
            at = branch["at"]
            if (
                name not in allowed
                or not 2 <= at < len(row["actions"])
                or not branch["suffix"]
                or branch["suffix"][0] == row["actions"][at]
            ):
                raise ValueError("Invalid box choice")
        if full:
            for side in (None, *row["branches"]):
                item = row["branches"].get(side, row)
                sizes = {}
                flags = replay.measure(row, side, sizes=sizes)
                if flags != item["metrics"] or sizes != item["sizes"]:
                    raise ValueError("Incorrect deck or size at checkpoint")
        groups[panel].append(row)
    for panel, group in groups.items():
        if [r["index"] for r in group] != list(eligible(seeds[panel])):
            raise ValueError("Not every Pandora swap is included once")
    return groups


def verify(full=False):
    plan = read(ROOT / "plan.json")
    early = read(ROOT / "early.json")
    holdout = read(ROOT / "holdout.json")
    if (
        any(
            data[key] != plan[key]
            for data in (early, holdout)
            for key in ("hero", "baseline", "count", "open")
        )
        or holdout["arms"] != ["tight"]
        or list(holdout["masters"]) != ["holdout1", "holdout2"]
        or tuple(early["arms"]) != LATER_ARMS
        or list(early["masters"]) != ["early1", "early2"]
        or plan["hero"] != HERO
        or plan["baseline"] != "v1.15"
        or plan["count"] != 4096
        or tuple(plan["arms"]) != ARMS
        or tuple(plan["open"]) != OPENING
        or list(plan["masters"]) != ["box1", "box2"]
    ):
        raise ValueError("Unexpected box plan")
    check_power.verify_draws(
        [
            read(check_power.ROOT / "plan.json"),
            read(check_power.ROOT / "conditional.json"),
            read(check_stance.ROOT / "plan.json"),
            read(check_stance.ROOT / "followup.json"),
            plan,
            early,
            holdout,
        ]
    )
    result = report(records(plan, full), plan["mode"])
    if result != read(ROOT / "report.json"):
        raise ValueError("Box results do not match the recording")
    extra = records(early, full, archive="early")
    secondary = second_report(extra)
    if secondary != read(ROOT / "early-report.json"):
        raise ValueError("Early defense results do not match the recording")
    final = records(holdout, full, archive="holdout")
    confirmation = paired(final["holdout1"], final["holdout2"], plan["mode"])
    if confirmation != read(ROOT / "holdout-report.json"):
        raise ValueError("Holdout results do not match the recording")
    return {"first": result, "second": secondary, "holdout": confirmation}


def second_report(groups):
    return {key: paired(groups["early1"], groups["early2"], key) for key in LATER_ARMS}


def paired_totals(reports):
    """Pool the unchanged tight arm across disjoint starts. Count neither development nor balanced."""
    groups = [reports["first"], reports["second"]["tight"], reports["holdout"]]
    totals = {
        "starts": sum(g["combined"]["starts"] for g in groups),
        "floors": {
            floor: [
                sum(values)
                for values in zip(*(g["combined"]["floors"][floor] for g in groups), strict=True)
            ]
            for floor in ("34", "50", "55", "56", "57")
        },
    }
    gained, lost = totals["floors"]["57"][2:]
    n = gained + lost
    # Exact two-sided matched-pairs test conditional on the discordant starts.
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    totals["pWin"] = min(1.0, 2 * tail / 2**n)
    return totals


def play_pair(seed, arm):
    """Run from Neow using the standard native simulator and a frozen v1.15 control."""
    base = stance_release(check_versions(), HERO)
    version = "v1.16" if arm == "tight" else f"v1.16-{arm}"
    trial = {**base, "version": version, "search": {**base["search"], "boxPlan": arm}}
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        bundle_students(out)
        load = runpy.run_path(str(out / "policy.py"))["load_policy"]
        for release in (base, trial):
            yield play(seed, release, out, load, HERO)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Replay every action from Neow")
    parser.add_argument(
        "--seed", type=parse_seed, help="Play a single seed instead of verifying the archive"
    )
    parser.add_argument("--arm", choices=(*ARMS, "balanced"), default="tight")
    parser.add_argument("--actions", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        for stats, line in play_pair(args.seed, args.arm):
            if stats["floor"] >= 56:
                cycles = []
                check_power.breakdown(HERO, [(args.seed, [int(a) for _, a in line])], cycles=cycles)
                stats["cycles"] = cycles
            if args.actions:
                stats["actions"] = line
            print(json.dumps(stats))
    else:
        reports = verify(args.full)
        for key, data in (
            ("initial", reports["first"]),
            ("replication", reports["second"]["tight"]),
            ("holdout", reports["holdout"]),
        ):
            print(key, json.dumps(data["combined"]))
        print("All six draws", json.dumps(paired_totals(reports)))
