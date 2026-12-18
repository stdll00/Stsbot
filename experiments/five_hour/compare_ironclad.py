"""Evaluate two Ironclad projections with the same frozen encoder and Survival."""

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from stsbot.a20 import heart
from stsbot.a20.transfer import GroupedHead


class Compare(GroupedHead):
    """One environment is sufficient while both policies make identical decisions."""

    def pick(self, *args):
        selected = super().pick(*args)
        if not self.different and selected != self.previous.pick(*args):
            self.different = True
        return selected


def init(path, baseline):
    torch.set_num_threads(1)
    heart._init(Path("runs/a20/teacher"), baseline, "ironclad")
    with np.load(path, allow_pickle=False) as z:
        pair = Compare.load(z)
    pair.previous = heart.model
    heart.model = pair


def play(index):
    pair = heart.model
    pair.different = False
    task = (2026, index, "ironclad", "survival")
    candidate = heart._play(task)
    if not pair.different:
        return candidate, candidate
    heart.model = pair.previous
    try:
        previous = heart._play(task)
        return candidate, previous
    finally:
        heart.model = pair


def run(path, baseline, output, start, episodes, workers):
    with Path("experiments/ironclad/survival/paired.csv").open(newline="") as f:
        known = {int(r["index"]): r for r in csv.DictReader(f)}
    output.mkdir(parents=True, exist_ok=True)
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, baseline)]
    first = time.monotonic()
    with (
        ProcessPoolExecutor(workers, initializer=init, initargs=(path, baseline)) as pool,
        (output / "paired.csv").open("x", newline="") as f,
        (output / "candidate.jsonl").open("x") as new,
        (output / "previous.jsonl").open("x") as old,
    ):
        for n, (candidate, previous) in enumerate(
            pool.map(play, range(start, start + episodes)), 1
        ):
            index = candidate["index"]
            teacher = known[index]
            for record, stream, sha in zip((candidate, previous), (new, old), hashes, strict=True):
                if record["game_seed"] != int(teacher["game_seed"]):
                    raise ValueError("Mismatched seeds")
                print(
                    json.dumps(dict(record, model_sha256=sha), separators=(",", ":")),
                    file=stream,
                    flush=True,
                )
            row = {
                "index": index,
                "game_seed": candidate["game_seed"],
                "teacher": int(teacher["teacher"]),
                "previous": previous["heart_killed"],
                "candidate": candidate["heart_killed"],
                "actions_changed": int(candidate["actions"] != previous["actions"]),
            }
            if n == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if n == 1 or n % 10 == 0:
                print(n, round(time.monotonic() - first, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("models/a20/grouped.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=12000)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
