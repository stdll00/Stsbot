"""Check the new Neow panel, replay its Heart decisions, and summarize paired endpoints."""

import argparse
import json
from collections import Counter
from pathlib import Path

from sts_env import eval_seed

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_bounds import certify, hp_band
from scripts.verify_watcher_lines import paired, records, replay
from scripts.version_stats import paired_interval
from scripts.watcher_archive import trace
from scripts.watcher_coverage import sources
from scripts.watcher_exhaust import DEFAULT
from scripts.watcher_fresh import PLAN, seeds_for
from scripts.watcher_fresh_battles import OFFLINE, PUBLIC, battle, cohort, load_plan
from stsbot.a20.environment import Runs

DATA = PLAN.parent
METHODS = ("keyed", *PUBLIC)


def verify_act3(row, seed):
    """Replay the occasional Act III clear and confirm there was no Heart decision."""
    game = Runs(1, 2026, [seed], character=study.HERO)
    for i, action in enumerate(row["act3"]):
        obs = game.observe()
        state = obs["scalars"][0]
        if (
            state[game.schema.col("scalars", "floor")] >= 56
            or type(action) is not int
            or not 0 <= action < obs["mask"].shape[1]
            or not obs["mask"][0, action]
        ):
            raise ValueError("Invalid Act III replay")
        if bool(game.step([action])["terminated"][0]) != (i + 1 == row["steps"]):
            raise ValueError("Different end of Act III")
    result = game.result(0)
    if result["floor"] != 52 or result["outcome"] != "VICTORY" or result["heart_killed"]:
        raise ValueError("Unexpected result for a non-Heart victory")
    return {
        "index": row["index"],
        "seed": str(seed),
        "last_observed_keys": [
            key
            for key in ("ruby", "sapphire", "emerald")
            if state[game.schema.col("scalars", key + "_key")]
        ],
    }


def check_offline(game, entry, result, solved, show=None):
    if solved:
        if result is not None:
            raise ValueError("Searched an already solved start")
        return "solved"
    if result is None:
        raise ValueError("Missing retrospective search")
    attempts = result["attempts"]
    names = [row[0] for row in attempts]
    if not names or names != list(OFFLINE[:-1][: len(names)]):
        raise ValueError("Unexpected sequence of searches")
    if any(nodes <= 0 or not 1 <= turn <= 16 for _, nodes, turn in attempts):
        raise ValueError("Impossible search size")
    status = result["status"]
    if "tree" in result:
        if len(names) != len(OFFLINE) - 1 or result["tree"]["status"] != status:
            raise ValueError("Wrong terminal search")
        if not 0 <= result["tree"]["nodes"] <= DEFAULT:
            raise ValueError("Exceeded branch budget")
        if status == "death":
            certify(entry, result["tree"], study.s["obs_overflow"])
        source = "trees"
    elif status == "win":
        source = names[-1]
    else:
        raise ValueError("No final search on an unsolved entrance")
    if status == "win":
        if not replay(game, entry, result["actions"], source, show=show == "witness")[0]:
            raise ValueError("Invalid retrospective victory")
        return source
    if status not in ("open", "death") or result["actions"]:
        raise ValueError("Inconsistent retrospective result")
    return status


def check_battle(row, result, show=None):
    if row["seed"] != result["seed"] or row["index"] != result["index"]:
        raise ValueError("Wrong seed or index")
    game = study.game
    start, hp, victory = trace(game.schema, int(row["seed"]), row["baseline"])
    entry = study.entrance(row)
    if entry is None or result["hp"] != hp or set(result["public"]) != set(PUBLIC):
        raise ValueError("Different entrance or policy list")
    wins = {}
    wins["keyed"], _ = replay(game, entry, row["baseline"][start:], "keyed", show=show == "keyed")
    terminal = game.result(0)
    if (
        bool(wins["keyed"]) != victory
        or terminal["outcome"] != row["outcome"]
        or terminal["floor"] != row["floor"]
    ):
        raise ValueError("Different keyed result")
    for name in PUBLIC:
        policy = result["public"][name]
        wins[name], _ = replay(
            game, entry, policy["moves"], name, policy["stats"], show=show == name
        )
    offline = check_offline(game, entry, result["offline"], any(wins.values()), show)
    if show == "witness" and offline not in OFFLINE:
        raise ValueError("No separate retrospective victory for this seed")
    return {k for k, v in wins.items() if v}, offline


def summarize(wins, offline, plan, arrivals):
    a, b = plan["reference"], plan["challenger"]
    pair = paired(wins[a], wins[b])
    if not arrivals:
        raise ValueError("No Heart encounters")

    def interval(n):
        return [
            round(float(x), 6)
            for x in paired_interval((pair["wins"], pair["gained"], pair["lost"]), n)
        ]

    found = len(set.union(*wins.values()))
    total = found + sum(offline[k] for k in OFFLINE)
    if offline["solved"] != found or total + offline["open"] + offline["death"] != arrivals:
        raise ValueError("Unaccounted Heart result")
    return {
        "starts": plan["n"],
        "heart_entrances": arrivals,
        "wins": {method: len(v) for method, v in wins.items()},
        "wide_vs_continued": {
            **pair,
            "neow_delta_pp": round(100 * (pair["gained"] - pair["lost"]) / plan["n"], 6),
            "heart_delta_pp": round(100 * (pair["gained"] - pair["lost"]) / arrivals, 6),
            "neow_delta_ci95_pp": interval(plan["n"]),
            "heart_delta_ci95_pp": interval(arrivals),
        },
        "secondary_vs_continued": {k: paired(wins[a], wins[k]) for k in plan["secondary"]},
        "wins_across_public_methods": found,
        "offline_additions": {k: offline[k] for k in OFFLINE},
        "verified_wins": total,
        "forced_deaths": offline["death"],
        "unresolved": offline["open"],
    }


def verify(root, seed=None, show=None, *, recompute=False):
    plan = load_plan()
    pilot = plan["excluded_pilot"]
    excluded = {int(row["seed"]) for _, row in sources()}
    excluded.update(int(eval_seed(int(pilot["master"]), i)) for i in range(pilot["n"]))
    seeds = seeds_for(plan)
    if excluded.intersection(seeds):
        raise ValueError("Overlap with pilot or development cases")
    rows = list(cohort(root / "runs.jsonl.gz", plan))
    entries = records(root / "battles.jsonl.gz")
    if set(entries) != {r["seed"] for r in rows}:
        raise ValueError("Different fresh Heart cohorts")
    if seed and seed not in entries:
        raise ValueError("Unknown seed")
    study.setup()
    wins = {name: set() for name in METHODS}
    offline = Counter()
    bands = {}
    nodes = Counter()
    examples = []
    for row in rows:
        key = row["seed"]
        if seed and key != seed:
            continue
        if recompute and battle(row) != entries[key]:
            raise ValueError(f"Different search result for {key}")
        solved, status = check_battle(row, entries[key], show)
        for name in solved:
            wins[name].add(key)
        offline[status] += 1
        for name in PUBLIC:
            nodes[name] += entries[key]["public"][name]["stats"]["nodes"]
        band = hp_band(entries[key]["hp"])
        group = bands.setdefault(band, {"n": 0, "public": 0, "offline": 0, "open": 0, "death": 0})
        group["n"] += 1
        group["public" if solved else "offline" if status in OFFLINE else status] += 1
        if status != "open":
            examples.append(
                {
                    "index": row["index"],
                    "seed": key,
                    "hp": entries[key]["hp"],
                    "public": sorted(solved),
                    "offline": None if solved else status,
                }
            )
        if seed:
            return {"seed": key, "won": sorted(solved), "offline": status}
    return {
        **summarize(wins, offline, plan, len(rows)),
        "act3_only": [
            verify_act3(row, seeds[row["index"]])
            for row in read_rows(root / "runs.jsonl.gz")
            if "act3" in row
        ],
        "public_nodes": nodes,
        "by_hp": dict(sorted(bands.items())),
        "examples": examples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed")
    p.add_argument("--show", choices=(*METHODS, "witness"))
    p.add_argument("--recompute", action="store_true", help="Also run the frozen searches again")
    args = p.parse_args()
    if args.show and not args.seed:
        p.error("--show needs --seed")
    result = verify(args.root, args.seed, args.show, recompute=args.recompute)
    if (
        args.root == DATA
        and not args.seed
        and result != json.loads((DATA / "report.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different fresh report")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
