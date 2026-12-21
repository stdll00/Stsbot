"""Continue both floor-33 policies from each held-out parent, once per actual deck."""

import argparse
import gzip
import hashlib
import json
import runpy
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.mixed_city import COHORTS, load_parents
from scripts.model_versions import check_versions
from scripts.play_browser import play
from scripts.seed_audit import read_rows, replay
from scripts.seed_pages import bundle_students
from scripts.version_stats import summarize


def init_worker(dirs, hero, model):
    global load_policy, bundles, character, release
    bundles, character, release = dirs, hero, model
    load_policy = runpy.run_path(str(dirs[0] / "policy.py"))["load_policy"]


def compare(row):
    games = [
        play(row["seed"], release, directory, load_policy, character, city_prefix=row["actions"])
        for directory in bundles
    ]
    a, b = [[action for _, action in moves] for _, moves in games]
    return {
        "hero": character,
        "panel": "test",
        "seed": str(row["seed"]),
        "index": row["index"],
        "floors": [game["floor"] for game, _ in games],
        "hearts": [game["heart_killed"] for game, _ in games],
        "actions": [a, b if b != a else None],
    }


def summarize_matches(hero, parents, rows):
    for row, parent in zip(rows, parents, strict=True):
        if (
            row["panel"] != "test"
            or row["hero"] != hero
            or row["index"] != parent["index"]
            or int(row["seed"]) != parent["seed"]
            or any(
                actions is not None and actions[: len(parent["actions"])] != parent["actions"]
                for actions in row["actions"]
            )
        ):
            raise ValueError("Each test start must have exactly one matching pair")
    replay(rows)
    return summarize(hero, ["published", "candidate"], np.array([r["floors"] for r in rows]))


def evaluate(root, hero, workers, *, verify=False):
    model = check_versions()["models"][hero]
    choice = json.loads((root / "selection.json").read_text(encoding="utf8"))
    baseline = json.loads((root / "test.json").read_text(encoding="utf8"))
    _, parents = load_parents(root, hero)
    scores = choice["dev"]
    if choice["candidate"] != min(scores, key=scores.get):
        raise ValueError("Candidate must be selected on dev alone")
    candidate = root / choice["candidate"]
    if (
        hashlib.sha256(candidate.read_bytes()).hexdigest() != choice["sha256"]
        or baseline["candidate"]["sha256"] != choice["sha256"]
        or baseline["published"]["sha256"] != model["search"]["city"]["sha256"]
        or baseline["test"]["fresh"]["parents"] != len(parents["test"])
    ):
        raise ValueError("Expected the two frozen models")
    if verify:
        rows = list(read_rows(root / "games.jsonl.gz"))
        return summarize_matches(hero, parents["test"], rows)
    with TemporaryDirectory() as tmp:
        dirs = [Path(tmp) / name for name in ("published", "candidate")]
        dirs[0].mkdir()
        bundle_students(dirs[0])
        shutil.copytree(*dirs)
        shutil.copyfile(candidate, dirs[1] / f"{hero}-city.npz")
        with ProcessPoolExecutor(
            max_workers=workers, initializer=init_worker, initargs=(dirs, hero, model)
        ) as pool:
            rows = list(pool.map(compare, parents["test"]))
    data = summarize_matches(hero, parents["test"], rows)
    with gzip.open(root / "games.jsonl.gz", "wt") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--character", choices=COHORTS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--verify", action="store_true", help="Check saved decisions without inference"
    )
    args = parser.parse_args()
    for hero in [args.character] if args.character else COHORTS:
        print(evaluate(args.root / hero, hero, args.workers, verify=args.verify), flush=True)


if __name__ == "__main__":
    main()
