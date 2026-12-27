"""Compare frozen public planners from each new Heart entrance, then search for witnesses."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_lines import replay
from scripts.watcher_coverage import planner
from scripts.watcher_exhaust import DEFAULT, explore
from scripts.watcher_fresh import PLAN, ROOT, check_terminal, seeds_for
from scripts.watcher_paths import PROFILES, AlternateLines
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.review import restore

PUBLIC = ("continued", "wide", "spread12", "spread24")
OFFLINE = ("expanded", *PROFILES, "trees")


def load_plan():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    if (plan["reference"], plan["challenger"], *plan["secondary"]) != PUBLIC or [
        *OFFLINE[:-1],
        f"exhaust up to {DEFAULT} transitions",
    ] != plan["witness_search"]:
        raise ValueError("The evaluation plan changed")
    return plan


def cohort(path, plan):
    """An action list is required if and only if there was a Heart decision."""
    seeds = seeds_for(plan)
    for i, (seed, row) in enumerate(zip(seeds, read_rows(path), strict=True)):
        if row["index"] != i or row["steps"] < 1:
            raise ValueError("Missing or out-of-order Neow start")
        if not 0 <= row["floor"] <= 57 or row["outcome"] not in (
            "DEATH",
            "VICTORY",
            "STALLED",
            "TURN_CAP",
            "DECISION_CAP",
        ):
            raise ValueError("Invalid terminal outcome")
        if (row["floor"] >= 56) != ("baseline" in row) or (
            row["floor"] != 52 and row["floor"] < 56 and row["outcome"] == "VICTORY"
        ):
            raise ValueError("Inconsistent cohort membership")
        check_terminal("baseline" in row, row["floor"], row["outcome"], row["floor"] == 57)
        if row["floor"] == 52 and row["outcome"] == "VICTORY":
            if len(row.get("act3", [])) != row["steps"]:
                raise ValueError("Missing Act III actions")
        elif "act3" in row:
            raise ValueError("Incorrect Act III record")
        if row["floor"] >= 56:
            if row.get("seed") != str(seed) or len(row.get("baseline", [])) != row["steps"]:
                raise ValueError("Different Heart source")
            yield row


def find_witness(entry):
    attempts = []
    for name in OFFLINE[:-1]:
        restore(study.game, entry)
        beam = (
            RecordedLines(study.game, width=72, carry=36, depth=20)
            if name == "expanded"
            else AlternateLines(study.game, name)
        )
        actions = beam.finish(turns=16)
        if beam.invalid or study.game.env.pool_live:
            raise ValueError("Incomplete search")
        attempts.append([name, beam.nodes, beam.last_turn])
        if actions:
            return {"attempts": attempts, "status": "win", "actions": actions}
    tree = explore(study.game, entry)
    return {
        "attempts": attempts,
        "tree": {k: v for k, v in tree.items() if k != "actions"},
        "status": tree["status"],
        "actions": tree["actions"],
    }


def battle(row):
    entry = study.entrance(row)
    if entry is None:
        raise ValueError("Missing Heart entrance")
    records = {}
    for name in PUBLIC:
        moves, stats = study.play(entry, public=True, later=True, planner=planner(name))
        del stats["seconds"]
        replay(study.game, entry, moves, name, stats)
        records[name] = {"moves": moves, "stats": stats}
    # Recorded-world information is only consulted after all public play is complete.
    offline = None
    if row["outcome"] != "VICTORY" and not any(r["stats"]["win"] for r in records.values()):
        offline = find_witness(entry)
        if offline["actions"] and not replay(study.game, entry, offline["actions"], "witness")[0]:
            raise ValueError("Invalid witness")
    return {
        "index": row["index"],
        "seed": row["seed"],
        "hp": int(entry.observation()["scalars"][0, study.s["hp"]]),
        "public": records,
        "offline": offline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    entrants = list(cohort(args.root / "runs.jsonl.gz", load_plan()))
    path = args.root / "battles.jsonl.gz"
    tmp = path.with_suffix(".partial")
    start = time.perf_counter()
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for n, result in enumerate(pool.map(battle, entrants), 1):
            print(json.dumps(result, separators=(",", ":")), file=f)
            if n % 16 == 0 or n == len(entrants):
                print(n, len(entrants), round(time.perf_counter() - start, 1), flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
