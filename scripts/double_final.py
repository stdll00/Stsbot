"""Replay the selected pair, or explore v1.8's Act IV search after the pair."""

import argparse
import gzip
import json
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import replay_games

from scripts.check_double import HEROES, ROOT
from scripts.model_versions import check_versions, combined_release, double_release
from scripts.play_browser import play
from scripts.seed_audit import read_rows, replay, row_key
from scripts.seed_pages import bundle_students
from stsbot.a20.environment import Runs, config_for


def starts(rows, floor):
    for row in rows:
        if row["hero"] not in HEROES:
            continue
        side = int(floor == 55)
        if row["floors"][side] >= floor:
            yield row, floor


def init(directory, releases):
    global bundle, policies, load_policy, schemas
    bundle, policies = directory, releases
    load_policy = runpy.run_path(str(bundle / "policy.py"))["load_policy"]
    schemas = {h: Runs(1, 0, character=h).schema for h in HEROES}


def continue_run(job):
    row, floor = job
    _, hero, _, seed = row_key(row)
    side = int(floor == 55)
    before = row["actions"][side] or row["actions"][0]
    schema = schemas[hero]
    obs = schema.alloc_rows(len(before), tables=["scalars", "mask"])
    result = replay_games(
        config_for(hero),
        [seed],
        np.asarray(before, np.int32),
        [0, len(before)],
        None,
        obs,
        num_threads=1,
    )
    if result["status"][0] or not result["terminated"][0] or result["t"][0] != len(before):
        raise ValueError("Invalid reference episode")
    start = int(np.flatnonzero(obs["scalars"][:, schema.col("scalars", "floor")] == floor)[0])
    stats, moves = play(
        seed, policies[hero], bundle, load_policy, hero, prefix=before[:start], start_floor=floor
    )
    after = [a for _, a in moves]
    pair = {
        "panel": row["panel"],
        "hero": hero,
        "index": row["index"],
        "seed": str(seed),
        "floors": [row["floors"][side], stats["floor"]],
        "hearts": [row["hearts"][side], stats["heart_killed"]],
        "actions": [before, after if after != before else None],
    }
    return pair


def rollout(rows, floor, workers):
    info = check_versions()
    variant = combined_release if floor == 55 else double_release
    releases = {h: variant(info, h) for h in HEROES}
    with TemporaryDirectory() as tmp:
        bundle_students(Path(tmp))
        with ProcessPoolExecutor(
            max_workers=workers, initializer=init, initargs=(Path(tmp), releases)
        ) as pool:
            pairs = list(pool.map(continue_run, starts(rows, floor)))
    replay(pairs, shared_until={h: floor for h in HEROES})
    return pairs


def generate(rows, floor, workers, output):
    selected = [row for row, _ in starts(rows, floor)]
    pairs = rollout(selected, floor, workers)
    if floor == 50:
        for original, pair in zip(selected, pairs, strict=True):
            if pair != original:
                raise ValueError(f"Different continuation at {row_key(pair)}")
    for h in HEROES:
        values = np.asarray([r["floors"] for r in pairs if r["hero"] == h])
        print(h, len(values), {k: (values >= k).sum(0).tolist() for k in (55, 56, 57)})
    if output:
        data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in pairs)
        output.write_bytes(gzip.compress(data.encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--combine",
        type=Path,
        help="Explore the two trials together and save these pairs separately",
    )
    args = parser.parse_args()
    generate(
        read_rows(ROOT / "rows.jsonl.gz"), 55 if args.combine else 50, args.workers, args.combine
    )


if __name__ == "__main__":
    main()
