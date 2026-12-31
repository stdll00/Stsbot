"""Generate every A20H prefix and play the established Act IV control from it."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from scripts.eval_silent_deck import CHUNK, collect, concatenate
from scripts.eval_silent_shield import check, continue_run
from scripts.silent_forecast import write_rows
from scripts.silent_shield_starts import shield_start
from stsbot.a20.environment import Runs
from stsbot.cli import positive, seed_value


def read_one(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        (row,) = map(json.loads, f)
    return row


def deck_block(cache, seed, first, count):
    """Reuse the exact batched deck runner, including its cache identity checks."""
    path = collect(("deck", seed, first, count, cache / "deck"))
    for row in concatenate([path]):
        if (
            row["character"] != "silent"
            or row["ascension"] != 20
            or row["start_floor"] != 0
            or row.get("split", "eval") != "eval"
            or row["illegal_actions"]
            or row["decisions"] != len(row["actions"])
            or bool(row["heart_killed"])
            and row["act"] != 4
        ):
            raise ValueError(f"Unexpected deck run at {row['index']}")
        yield row


def control(source, cache):
    """Play from the first Shield and Spear action. Do not condition on surviving it."""
    path = cache / "shield" / f"{source['index']}.jsonl.gz"
    row = read_one(path) if path.exists() else continue_run(source)
    checked = check(source, row)
    if checked["start"] != source["start"] or row["seed"] != source["seed"]:
        raise ValueError("Mismatched Act IV boundary")
    if not path.exists():
        write_rows(path, [row])
    return checked


def sources(block, schema):
    for row in block:
        if row["act"] == 4:
            yield shield_start(row, "deck", "prospective", schema=schema)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--count", type=positive, required=True)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=positive, default=1)
    parser.add_argument("--stage", choices=("all", "deck", "shield"), default="all")
    args = parser.parse_args()
    if not 0 <= args.lane < args.lanes:
        parser.error("--lane must be in [0, --lanes)")
    torch.set_num_threads(1)
    schema = Runs(1, 2026, character="silent").schema
    for first in range(args.lane * CHUNK, args.count, args.lanes * CHUNK):
        n = min(CHUNK, args.count - first)
        if args.stage == "shield" and not (args.cache / "deck" / f"deck-{first}.jsonl.gz").exists():
            raise FileNotFoundError(f"Missing deck block at {first}")
        block = list(deck_block(args.cache, args.seed, first, n))
        if args.stage != "deck":
            for source in sources(block, schema):
                control(source, args.cache)
        print("Completed block", first // CHUNK, flush=True)


if __name__ == "__main__":
    main()
