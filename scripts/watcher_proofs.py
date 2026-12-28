"""Prioritize small Watcher trees for exhaustive verification of all legal moves."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import certify, hp_band
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_coverage import sources
from scripts.watcher_exhaust import solve
from stsbot.a20.review import restore

LIMIT = 1 << 22


def estimate(entry, seed, width=48):
    """Thin each live level uniformly. This ONLY orders jobs, never certifies a result."""
    game = study.game
    restore(game, entry)
    env = game.env
    rng = np.random.default_rng(int(seed))
    weight = 1
    size = 0
    try:
        slots = env.pool_roots([0], None)
        masks = game.observe()["mask"]
        for depth in range(1, 32):
            parents, moves = np.nonzero(masks)
            size += len(moves) * weight
            out = env.alloc_pool_block(len(moves))
            children = env.pool_expand(slots[parents], moves, out)
            env.pool_release(slots)
            if out["error_code"].any() or out["truncated"].any():
                raise ValueError("Invalid size probe")
            live = np.flatnonzero(out["terminated"] == 0)
            if not len(live) or size >= 1e9:
                break
            if len(live) > width:
                weight *= len(live) / width
                live = rng.choice(live, width, replace=False)
            slots = children[live]
            env.pool_release(np.delete(children, live))
            masks = out["mask"][live]
        return int(size), depth
    finally:
        env.pool_clear()


def pending():
    """Freeze eligibility before any of the larger trees are inspected."""
    restarts = records(DATA / "restarts.jsonl.gz")
    closing = records(DATA / "closing.jsonl.gz")
    keys = {
        seed
        for seed, row in restarts.items()
        if not row["actions"] and not closing.get(seed, {}).get("actions")
    }
    jobs = {s["seed"]: (p, s) for p, s in sources() if s["seed"] in keys}
    if jobs.keys() != keys or len(keys) != 419:
        raise ValueError("Different set of open fights")
    return jobs


def probe(job):
    panel, source = job
    seed = source["seed"]
    size, depth = estimate(study.entrance(source), seed)
    return {"seed": seed, "panel": panel, "estimate": size, "probe_depth": depth}


def budget(size):
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Expected a positive estimate")
    if size > LIMIT:
        return 0
    # Double the smallest power of two covering the estimate, with a 2**21 minimum.
    return 1 << (1 + max(20, (size - 1).bit_length()))


def schedule(jobs, probes):
    if jobs.keys() != probes.keys():
        raise ValueError("Missing size probe")
    for seed, row in sorted(probes.items(), key=lambda item: item[1]["estimate"]):
        if row["panel"] != jobs[seed][0] or not 1 <= row["probe_depth"] <= 31:
            raise ValueError("Invalid size probe")
        cap = budget(row["estimate"])
        if cap:
            yield (*jobs[seed], cap)


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf8") as f:
        for i, row in enumerate(rows, 1):
            print(json.dumps(row, separators=(",", ":")), file=f)
            if i % 10 == 0:
                print(i, flush=True)
    tmp.replace(path)


def check(job, *, details=False):
    source, row = job
    entry = study.entrance(source)
    if int(entry.observation()["scalars"][0, study.s["hp"]]) != row["hp"]:
        raise ValueError("Different initial HP")
    by_turn = {}

    def visit(obs, deaths):
        turn = int(obs["scalars"][0, study.s["turn"]])
        boss = int(obs["monsters"][0, 0, study.enemy_hp])
        group = by_turn.setdefault(turn, {"min_heart_at_decision": boss, "deaths": 0})
        group["min_heart_at_decision"] = min(group["min_heart_at_decision"], boss)
        group["deaths"] += deaths

    if row["status"] == "death":
        certify(entry, row, study.s["obs_overflow"], visit=visit if details else None)
        if details:
            return {**row, "by_last_decision": dict(sorted(by_turn.items()))}
    if row["status"] == "win" and not replay(study.game, entry, row["actions"], "enumerated")[0]:
        raise ValueError("Invalid victory")
    if details:
        return row
    return row["seed"]


def summarize(jobs, probes, rows):
    trees = records(DATA / "trees.jsonl.gz")
    previous = json.loads((DATA / "closing.json").read_text(encoding="utf8"))
    groups = previous["groups"]
    selected = {source["seed"]: cap for _, source, cap in schedule(jobs, probes)}
    if selected.keys() != rows.keys():
        raise ValueError("Incorrect set of exhaustive searches")
    counts = Counter()
    nodes = leaves = 0
    forced = []
    for seed, cap in selected.items():
        tree, row = trees[seed], rows[seed]
        status = row["status"]
        if (
            tree["status"] != "open"
            or row["panel"] != tree["panel"]
            or row["hp"] != tree["hp"]
            or row["budget"] != cap
            or not tree["nodes"] < row["nodes"] <= cap
            or not tree["leaves"] <= row["leaves"] < row["nodes"]
            or row["depth"] < tree["depth"]
            or status not in {"win", "death", "open"}
            or bool(row["actions"]) != (status == "win")
            or row.get("reason") != ("budget" if status == "open" else None)
        ):
            raise ValueError("Inconsistent exhaustive result")
        counts[status] += 1
        if status == "open":
            continue
        if status == "death":
            nodes += row["nodes"]
            leaves += row["leaves"]
            forced.append(seed)
        for key in ("all", row["panel"], hp_band(row["hp"])):
            group = groups[key]
            group["open"] -= 1
            metric = "death" if status == "death" else "wins"
            group[metric] = group.get(metric, 0) + 1
    return {
        "groups": groups,
        "probed": len(probes),
        "selected": len(rows),
        "outcomes": counts,
        "forced_deaths": forced,
        "death_nodes": nodes,
        "death_leaves": leaves,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", help="Independently verify one selected archive seed")
    p.add_argument("--output", type=Path)
    p.add_argument("--run", action="store_true", help="Regenerate probes and trees")
    args = p.parse_args()
    if args.run and (args.seed or args.output):
        p.error("--seed and --output apply to verification")
    if args.seed and args.output:
        p.error("--output requires the full panel")
    root = args.root or (study.ROOT if args.run else DATA)
    jobs = pending()
    probe_file = root / "size-probes.jsonl.gz"
    searches = root / "enumerated.jsonl.gz"
    if args.run:
        with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
            save(probe_file, pool.map(probe, jobs.values()))
            save(searches, pool.map(solve, schedule(jobs, records(probe_file))))
        return
    rows = records(searches)
    report = summarize(jobs, records(probe_file), rows)
    if args.seed:
        if args.seed not in rows:
            p.error("Seed outside the selected cases")
        study.setup()
        result = check((jobs[args.seed][1], rows[args.seed]), details=True)
        print(json.dumps(result, indent=2))
        return
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        cases = ((jobs[s][1], row) for s, row in rows.items())
        for i, seed in enumerate(pool.map(check, cases), 1):
            print(i, seed, flush=True)
    if root == DATA and report != json.loads((DATA / "enumerated.json").read_text(encoding="utf8")):
        raise ValueError("Different exhaustive report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
