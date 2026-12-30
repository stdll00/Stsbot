"""Estimate Act II progress from paired choices at the first Silent boss."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import train_seed

from scripts.silent_forecast import Pilot, Run, Runner, write_rows
from stsbot.a20.tactics import RELICS, SOURCE, VERB

ROOT = Path(__file__).resolve().parents[1] / "experiments"
PARENTS = ROOT / "silent-strategy/tactics/tactics.jsonl.gz"
SHARDS = 4
TRIALS = 2


def candidates(obs, kind, view):
    if kind == "boss_card":
        offer = view.describe(obs, 0)
        if offer:
            return offer["choices"], [name or "SKIP" for name in offer["names"]]
    else:
        choices = [int(a) for a in np.flatnonzero(obs["mask"][0]) if VERB[a] == "CHOOSE_OPTION"]
        return choices, [RELICS[obs["options"][0, SOURCE[a], 1]] for a in choices]
    return [], []


@torch.inference_mode()
def collect(shard):
    pilot = Pilot(128, "control")
    runner = Runner(pilot, 4)
    records, outputs = [], []
    with gzip.open(PARENTS, "rt", encoding="utf8") as f:
        for row in map(json.loads, f):
            i = row["index"]
            if i % SHARDS != shard:
                continue
            for item in row["reviews"]:
                kind, step = item["reason"], item["step"]
                if (kind, item["floor"]) not in (("boss_card", 16), ("boss_relic", 17)):
                    continue
                prefix = row["actions"][:step]
                seed = int(row["game_seed"])
                parent = Run(i, seed, prefix).snapshot()
                choices, names = candidates(parent.observation(), kind, pilot.plan.rewards)
                if len(choices) < 2 or item["choice"] not in choices:
                    continue
                scores = [[None] * len(names) for _ in range(TRIALS)]
                records.append(
                    {
                        "index": i,
                        "step": step,
                        "kind": kind,
                        "choices": choices,
                        "names": names,
                        "prior": item["choice"],
                        "scores": scores,
                    }
                )
                for trial in range(TRIALS):
                    # Each alternative gets the same synthetic world. The
                    # frozen continuation has no access to the recorded outcome.
                    world = parent.copy()
                    world.determinize(int(train_seed(943271, i, TRIALS * step + trial)))
                    for k, action in enumerate(choices):
                        run = Run(len(outputs), seed, prefix.copy(), offset=step)
                        run.episode = world
                        outputs.append((scores[trial], k))
                        runner.ready.append((world, action, run))
    print("shard", shard, "branches", len(outputs), flush=True)
    for row in runner.play([]):
        dest, k = outputs[row["index"]]
        dest[k] = [row["floor"], row["act"], row["heart_killed"]]
    if any(None in scores for r in records for scores in r["scores"]):
        raise ValueError("Incomplete paired outcomes")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=int, choices=range(SHARDS))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_rows(args.output, collect(args.shard))


if __name__ == "__main__":
    main()
