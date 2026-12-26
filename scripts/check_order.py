"""Re-evaluate the Watcher hand-order experiment from identical Heart entrances."""

import argparse
import json
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import replay_games

from scripts import check_power, seed_audit
from scripts.check_box import HERO, ROOT, moves, releases
from scripts.play_browser import play
from scripts.seed_pages import bundle_students
from stsbot.a20.environment import Runs, config_for

GROUPS = {
    "hands": ("hands",),
    "original": ("trials", "early", "holdout"),
    "slime": ("slime",),
    "history": (),
}


def entries(group):
    if group == "history":
        yield from check_power.history(HERO)
        return
    for name in GROUPS[group]:
        for row in seed_audit.read_rows(ROOT / f"{name}.jsonl.gz"):
            if row["panel"] != "fixed" and row["branches"].get("tight", row)["floor"] >= 56:
                yield row["seed"], moves(row, "tight")


def jobs(groups):
    """Keep only the prefix for the historical training bank. Its old policy differed."""
    schema = Runs(1, 0, character=HERO).schema
    seen = set()
    for group in groups:
        for seed, actions in entries(group):
            n = len(actions)
            obs = schema.alloc_rows(n, tables=["scalars", "mask"])
            result = replay_games(
                config_for(HERO),
                [int(seed)],
                np.asarray(actions, np.int32),
                [0, n],
                None,
                obs,
                num_threads=1,
            )
            if result["status"][0] or not result["terminated"][0] or result["t"][0] != n:
                raise ValueError("Invalid recorded game")
            at = np.flatnonzero(obs["scalars"][:, 3] == 56)
            if not len(at) and group == "history":
                continue
            if not len(at) or int(seed) in seen:
                raise ValueError("Missing or duplicate Heart entrance")
            seen.add(int(seed))
            prefix = actions[: at[0]]
            yield group, str(seed), prefix, None if group == "history" else actions


def initialize(directory, pair):
    global model_dir, policies, load
    model_dir, policies = directory, pair
    load = runpy.run_path(str(directory / "policy.py"))["load_policy"]


def compare(job):
    group, seed, prefix, control = job
    outcomes = []
    for release in policies:
        stats, line = play(int(seed), release, model_dir, load, HERO, prefix=prefix, start_floor=56)
        if stats["illegal_actions"]:
            raise ValueError("Illegal hand-order action")
        outcomes.append((int(stats["heart_killed"]), [int(a) for _, a in line], stats["hp"]))
    (old, a, _), (new, b, hp) = outcomes
    if control is not None and a != control:
        raise ValueError(f"Control changed on {seed}")
    change = None
    if a != b:
        at = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        change = {"seed": seed, "wins": [old, new], "at": at, "suffix": b[at:], "hp": hp}
    return group, old, new, change


def summarize(results):
    report = {}
    for key, before, after, change in results:
        data = report.setdefault(key, {"starts": 0, "wins": [0, 0], "changed": []})
        data["starts"] += 1
        data["wins"][0] += before
        data["wins"][1] += after
        if change:
            data["changed"].append(change)
    return report


def verify(groups, workers):
    expected = check_power.read(ROOT / "order-report.json")
    with TemporaryDirectory() as directory:
        out = Path(directory)
        bundle_students(out)
        with ProcessPoolExecutor(
            max_workers=workers, initializer=initialize, initargs=(out, releases("order"))
        ) as pool:
            report = summarize(pool.map(compare, jobs(groups)))
    if report != {k: expected[k] for k in groups}:
        raise ValueError("Hand-order results changed")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for key, data in verify([args.group] if args.group else GROUPS, args.workers).items():
        print(key, json.dumps(data))
