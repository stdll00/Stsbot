"""Compare frozen public planners from each new Heart entrance, then search for witnesses."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_lines import replay
from scripts.watcher_coverage import planner
from scripts.watcher_exhaust import DEFAULT, explore
from scripts.watcher_fresh import PLAN, ROOT, block_tag, check_terminal, save, seeds_for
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
    yield from entrances(path, seeds_for(plan), 0)


def check_start(seed, row, index):
    if not {"index", "steps", "floor", "outcome"} <= row.keys():
        raise ValueError("Incomplete Neow start")
    if row["index"] != index or row["steps"] < 1:
        raise ValueError("Missing or out-of-order Neow start")
    if not 0 <= row["floor"] <= 57 or row["outcome"] not in (
        "DEATH",
        "VICTORY",
        "STALLED",
        "TURN_CAP",
        "DECISION_CAP",
    ):
        raise ValueError("Invalid terminal outcome")
    if (row["floor"] >= 56) != ("baseline" in row) or ("seed" in row) != ("baseline" in row):
        raise ValueError("Inconsistent cohort membership")
    check_terminal("baseline" in row, row["floor"], row["outcome"], row["floor"] == 57)
    if row["floor"] == 52 and row["outcome"] == "VICTORY":
        if len(row.get("act3", [])) != row["steps"]:
            raise ValueError("Missing Act III actions")
    elif "act3" in row:
        raise ValueError("Incorrect Act III record")
    if row["floor"] >= 56 and (
        row.get("seed") != str(seed) or len(row.get("baseline", [])) != row["steps"]
    ):
        raise ValueError("Different Heart source")


def entrances(path, seeds, start):
    for i, (seed, row) in enumerate(zip(seeds, read_rows(path), strict=True), start):
        check_start(seed, row, i)
        if row["floor"] >= 56:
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


def score(pool, rows, evaluate=battle):
    for i, result in enumerate(pool.map(evaluate, rows), 1):
        if i % 5 == 0 or i == len(rows):
            print(i, "/", len(rows), flush=True)
        yield result


def score_blocks(root, plan, pool, *, followup=None):
    """Score committed generation blocks once. Publish only a complete panel."""
    tag = block_tag(plan, plan["device"])
    blocks = root / ("blocks-" + tag)
    if not blocks.is_dir():
        raise ValueError("Missing generation cache for this plan and device")
    name = "followup" if followup else "battles"
    cache = root / (name + "-" + tag)
    cache.mkdir(exist_ok=True)
    seeds = seeds_for(plan)
    all_rows = []
    results = []
    size = plan["block"]
    for start in range(0, len(seeds), size):
        path = blocks / f"{start:06d}.jsonl.gz"
        if not path.is_file():
            print("Stopped at pending block", start, flush=True)
            return
        rows = list(entrances(path, seeds[start : start + size], start))
        all_rows.extend(rows)
        if followup:
            select, evaluate = followup
            comparison = root / ("battles-" + tag) / path.name
            if not comparison.is_file():
                print("Stopped at pending comparison", start, flush=True)
                return
            rows = list(select(rows, read_rows(comparison)))
        else:
            evaluate = battle
        saved = cache / path.name
        if not saved.exists():
            began = time.perf_counter()
            save(score(pool, rows, evaluate), saved)
            print("Scored", start, len(rows), round(time.perf_counter() - began, 1), flush=True)
        for row, result in zip(rows, read_rows(saved), strict=True):
            if (row["index"], row["seed"]) != (result["index"], result["seed"]):
                raise ValueError("Mismatched cached battle")
            results.append(result)
    source = root / "runs.jsonl.gz"
    if not source.exists():
        print("Stopped before the full panel was assembled", flush=True)
        return
    if all_rows != list(cohort(source, plan)):
        raise ValueError("Different entrances in generation cache")
    if followup:
        comparison = root / "battles.jsonl.gz"
        if not comparison.is_file():
            print("Stopped before the full comparison was assembled", flush=True)
            return
        expected = [r["seed"] for r in select(all_rows, read_rows(comparison))]
        if expected != [r["seed"] for r in results]:
            raise ValueError("Follow-up selection changed")
    save(results, root / (name + ".jsonl.gz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--blocks", action="store_true", help="Resume from local generation blocks")
    args = parser.parse_args()
    plan = load_plan()
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        if args.blocks:
            score_blocks(args.root, plan, pool)
        else:
            rows = list(cohort(args.root / "runs.jsonl.gz", plan))
            save(score(pool, rows), args.root / "battles.jsonl.gz")


if __name__ == "__main__":
    main()
