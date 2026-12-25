"""Finish the paired v1.12 Watcher experiment from the cached GPU prefixes."""

import argparse
import gzip
import json
import runpy
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.check_supplies import HERO, ROOT, assignments, read, replay, summarize, totals
from scripts.model_versions import search_release, supply_release
from scripts.play_browser import play
from scripts.seed_pages import bundle_students
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.long_train import dump


def choose(scores, options):
    def rank(tag):
        previous, additional = scores[tag]
        ok = all(
            a[i] >= b[i]
            for a, b in zip(scores[tag], scores["deck"], strict=True)
            for i in (1, 2, 4)
        )
        return (
            ok,
            previous[4] + additional[4],
            previous[2] * additional[0] + additional[2] * previous[0],
            -options[tag]["trials"],
        )

    return max(options, key=rank)


def frozen_plan(root):
    plan = read(root / "plan.json")
    options = read(root / "arms.json")["options"]
    result = read(root / "selection.json")
    pick = choose(result["totals"], options)
    if result["pick"] != pick or read(root / "selected.json") != {
        **plan,
        "settings": options[pick],
    }:
        raise ValueError("Selection changed after development")
    earlier = {job[-1] for job in assignments(read(ROOT / "plan.json"))}
    fresh = assignments(plan, candidate="v1.12")
    if not earlier.isdisjoint(job[-1] for job in fresh):
        raise ValueError("Reused v1.11 draw")
    return read(root / "selected.json")


def cases(root, panel, plan, *, include_early=False):
    master = plan["masters"][panel]
    with gzip.open(root / HERO / f"r1-{panel}.json.gz") as stream:
        search = {r["index"]: r for r in json.load(stream)}
    for j in range(0, plan["count"], 1024):
        with gzip.open(root / f"{HERO}-{panel}-{j}.json.gz") as stream:
            initial = json.load(stream)
        if len(initial) != 1024:
            raise ValueError("Missing initial starts")
        for i, r in enumerate(sorted(initial, key=lambda t: t["index"]), j):
            seed = int(eval_seed(master, i))
            if i != r["index"] or seed != r["game_seed"] or r["illegal_actions"]:
                raise ValueError("Invalid GPU prefix")
            floor, actions = r["floor"], r["actions"]
            if floor >= 33:
                b = search.pop(i)
                if (
                    b["prior_floor"] != floor
                    or b["prefix"] + b["prior"] != actions
                    or b["game_seed"] != seed
                ):
                    raise ValueError("City prefix mismatch")
                if b["estimate"] < 0.9:
                    actions = b["prefix"] + b["city"]
                    floor = b["city_floor"]
            if include_early or floor >= 50:
                yield {"index": i, "seed": seed, "actions": actions, "floor": floor}
    if search:
        raise ValueError("Unmatched City cases")


def setup(directory, plan):
    global loader, bundle, schema, policies
    bundle = directory
    loader = runpy.run_path(str(bundle / "policy.py"))["load_policy"]
    schema = Runs(1, 1, character=HERO).schema
    info = read(Path("web/versions.json"))
    base = search_release(info, HERO)
    previous = supply_release(info, HERO)
    if base["version"] != plan["baseline"] or previous["version"] != plan["previous"]:
        raise ValueError("Changed control releases")
    policies = [
        base,
        previous,
        {
            **base,
            "version": plan["candidate"],
            "search": {**base["search"], "supplies": plan["settings"]},
        },
    ]


def branch(row):
    seed = row["seed"]
    moves = np.array(row["actions"], np.int32)
    obs = schema.alloc_rows(len(moves), tables=["scalars", "mask"])
    y = replay_games(config_for(HERO), [seed], moves, [0, len(moves)], None, obs, num_threads=1)
    if not y["terminated"][0] or y["status"][0] or y["t"][0] != len(moves):
        raise ValueError("Invalid floor 50 replay")
    cut = int(np.flatnonzero(obs["scalars"][:, schema.col("scalars", "floor")] == 50)[0])
    stats, a = play(
        seed, policies[0], bundle, loader, HERO, prefix=row["actions"][:cut], start_floor=50
    )
    result = {
        "index": row["index"],
        "seed": seed,
        "floor": stats["floor"],
        "base": [m for _, m in a],
    }
    if stats["illegal_actions"]:
        raise ValueError("Illegal base game")
    if stats["floor"] >= 53:
        start, _, base = replay(schema, seed, result["base"])
        prefix = result["base"][:start]
        scores = [base]
        for cfg in policies[1:]:
            stats, game = play(seed, cfg, bundle, loader, HERO, prefix=prefix, start_floor=53)
            actions = [m for _, m in game]
            pos, _, score = replay(schema, seed, actions)
            if pos != start or actions[:pos] != prefix or stats["illegal_actions"]:
                raise ValueError("Changed Act IV entrance")
            scores.append(score)
            result[cfg["version"]] = actions[start:]
        result["scores"] = scores
    return result


def report(n, scores):
    data = np.asarray(scores)
    return {
        "starts": n,
        "order": ["v1.10", "v1.11", "v1.12"],
        "totals": [totals(data[:, i]) for i in range(3)],
        "vs_base": summarize(n, data[:, [0, 2]]),
        "vs_previous": summarize(n, data[:, [1, 2]]),
    }


def wait_for(path, until):
    while not path.exists():
        if time.time() >= until:
            raise TimeoutError(str(path))
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    root = args.root
    until = time.time() + 6 * 3600
    wait_for(root / "selected.json", until)
    plan = frozen_plan(root)
    d = root / "frozen"
    d.mkdir(exist_ok=True)
    bundle_students(d)
    combined = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=setup, initargs=(d, plan)
    ) as pool:
        for panel in plan["masters"]:
            wait_for(root / HERO / f"r1-{panel}.json.gz", until)
            jobs = list(cases(root, panel, plan))
            file = root / f"{panel}-paired.jsonl"
            done = list(map(json.loads, file.open())) if file.exists() else []
            if len(done) > len(jobs) or any(a["seed"] != b["seed"] for a, b in zip(done, jobs)):
                raise ValueError("Mismatched partial draw")
            with file.open("a") as stream:
                for r in pool.map(branch, jobs[len(done) :]):
                    print(json.dumps(r, separators=(",", ":")), file=stream, flush=True)
                    done.append(r)
                    if len(done) % 32 == 0:
                        print(panel, len(done), len(jobs), flush=True)
            scores = [r["scores"] for r in done if "scores" in r]
            dump(root / f"{panel}-report.json", report(plan["count"], scores))
            combined.extend(scores)
    dump(root / "report.json", report(plan["count"] * len(plan["masters"]), combined))


if __name__ == "__main__":
    main()
