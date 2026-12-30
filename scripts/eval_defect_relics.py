"""Evaluate A20 boss relic choices on a fixed, unseen panel of complete Defect games."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from sts_env import eval_seed

from scripts.ascension_replay import verify
from scripts.defect_act1 import MODEL
from scripts.defect_city import read
from scripts.defect_endgame import SOURCE
from scripts.report_defect_relics import COHORTS, changes, compare
from stsbot.a20.defect_deck import DeckBuilder
from stsbot.a20.environment import Runs

PANEL = Path("experiments/defect-relics")
SEED = 8201491
EPISODES = 4096
IDENTITY = ("seed", "index", "game_seed", "character", "strategy", "model_sha256")


def check_panel(rows, previous):
    """Require every scheduled start in order, including deaths before the first offer."""
    if len(rows) != EPISODES:
        raise ValueError(f"Expected {EPISODES} evaluation starts")
    fingerprint = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    seen = set(previous)
    for i, row in enumerate(rows):
        game_seed = int(eval_seed(SEED, i))
        if (
            row["seed"] != SEED
            or row["index"] != i
            or row["game_seed"] != game_seed
            or game_seed in seen
            or row["character"] != "defect"
            or row["ascension"] != 20
            or row["strategy"] != "defect-act1"
            or row["model_sha256"] != fingerprint
            or row.get("heart_relics")
        ):
            raise ValueError(f"Wrong or reused reference start {i}")
        seen.add(game_seed)


def paired_results(before, after):
    """Check policy metadata as well as the first deviation and terminal replay."""
    for row in after:
        i = row["index"]
        if (
            not 0 <= i < len(before)
            or any(row[k] != before[i][k] for k in IDENTITY)
            or row["ascension"] != 20
            or row.get("heart_relics") is not True
        ):
            raise ValueError(f"Unmatched relic run {i}")
    return compare(before, after)


def compact(before, played):
    """Keep only changed records from two independent runs in identical batch order."""
    different = []
    for prior, row in zip(before, played, strict=True):
        if any(prior[k] != row[k] for k in IDENTITY):
            raise ValueError(f"Unpaired evaluation at index {prior['index']}")
        if prior != row:
            different.append(prior)
    builder = DeckBuilder(Runs(1, 0, character="defect").schema)
    result = []
    for start in range(0, len(different), 16):
        for prior, step, action, name in changes(different[start : start + 16], builder):
            row = played[prior["index"]]
            if row["actions"][: step + 1] != prior["actions"][:step] + [action]:
                raise ValueError(f"Different prefix or relic at index {row['index']}")
            result.append(dict(row, heart_relics=True, relic_step=step, relic=name))
    if len(result) != len(different):
        raise ValueError("Found a change outside the relic decisions")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=PANEL)
    parser.add_argument(
        "--played", type=Path, help="verify a full --heart-relics run and save changes"
    )
    args = parser.parse_args()
    reference = args.directory / "before20.jsonl.gz"
    output = args.directory / "changes20.jsonl.gz"
    before = read(reference)
    previous = (
        row["game_seed"]
        for name in ("parents", *COHORTS)
        for row in read(SOURCE / (name + ".jsonl.gz"))
    )
    check_panel(before, previous)
    print("Reference replay", verify(reference), flush=True)
    after = compact(before, read(args.played)) if args.played else read(output)
    summary = paired_results(before, after)
    if args.played:
        with gzip.open(output, "wt", encoding="utf8") as f:
            for row in after:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
