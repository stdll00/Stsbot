"""Pair each Silent boss relic with the other relics at the very same offer."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, replay_games, train_seed

from scripts.silent_credit_train import ROOT, Simulator, siblings, simulate
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import RELICS, SOURCE, VERB
from stsbot.cli import positive


def offers(schema, parents):
    cfg = config_for("silent", ascension=0)
    kind = schema.code("decision_kind", "BOSS_RELIC")
    screen = schema.col("scalars", "decision_kind")
    floor = schema.col("scalars", "floor")
    with gzip.open(parents, "rt") as data:
        for i, row in enumerate(map(json.loads, data)):
            seed = int(row["game_seed"])
            if row["index"] != i or seed != train_seed(681201, i, 0) or row["ascension"] != 0:
                raise ValueError("Unexpected training parent")
            acts = row["actions"]
            args = cfg, [seed], acts, [0, len(acts)]
            obs = schema.alloc_rows(len(acts), ("scalars", "mask", "options"))
            replay = replay_games(*args, None, obs, num_threads=1)
            if replay["status"][0] or not replay["terminated"][0] or replay["t"][0] != len(acts):
                raise ValueError("Incomplete training run")
            for t in np.flatnonzero(obs["scalars"][:, screen] == kind):
                choices = [
                    int(a) for a in np.flatnonzero(obs["mask"][t]) if VERB[a] == "CHOOSE_OPTION"
                ]
                if acts[t] not in choices or len(choices) != 3:
                    continue
                names = [RELICS[obs["options"][t, SOURCE[a], 1]] for a in choices]
                if len(set(names)) != 3:
                    raise ValueError("Overlapping relic choices")
                episode = replay_episodes(*args, [int(t)], num_threads=1)[0][0]
                f = int(obs["scalars"][t, floor])
                yield (
                    episode,
                    {
                        "parent": i,
                        "step": int(t),
                        "prior": acts[t],
                        "names": names,
                        "choices": choices,
                        "floor": f,
                        "worlds": [],
                    },
                )


def forks(schema, parents, repeats):
    for episode, row in offers(schema, parents):
        seeds = [
            train_seed(681202, row["parent"], row["floor"] * repeats + k) for k in range(repeats)
        ]
        yield from siblings(episode, row, seeds)


def fit(rows, repeats):
    """Mean advantage over the other two choices, shrunk toward no effect."""
    counts, sums = Counter(), Counter()
    disagreements = 0
    for row in rows:
        i, f = row["parent"], row["floor"]
        names = row["names"]
        if (
            f not in (17, 34)
            or len(names) != 3
            or len(set(names)) != 3
            or len(row["worlds"]) != repeats
        ):
            raise ValueError("Invalid relic offer")
        for k, world in enumerate(row["worlds"]):
            if int(world["seed"]) != train_seed(681202, i, f * repeats + k):
                raise ValueError("Unexpected relic seed")
            y = []
            for floor, act, outcome, killed in world["results"]:
                if floor < f or outcome in ("NONE", "ENGINE_ERROR", "UNIMPLEMENTED"):
                    raise ValueError("Invalid ending")
                clear = act == 4 or (act == 3 and outcome == "VICTORY")
                y.append(0.15 * (act >= 3) + 0.20 * (floor >= 50) + 0.55 * clear + 0.10 * killed)
            disagreements += int(len(set(y)) > 1)
            for name, score in zip(names, y, strict=True):
                key = f, name
                counts[key] += 1
                sums[key] += (3 * score - sum(y)) / 2
    return {
        "offers": len(rows),
        "repeats": repeats,
        "differences": disagreements,
        "values": {
            str(f): {
                name: round(sums[ff, name] / (counts[ff, name] + 40), 6)
                for ff, name in sorted(counts)
                if ff == f
            }
            for f in (17, 34)
        },
    }


def fit_file(output, repeats):
    schema = Runs(1, 0, character="silent", ascension=0).schema
    with gzip.open(output / "relics.jsonl.gz", "rt") as file:
        rows = list(map(json.loads, file))
    expected = offers(schema, output / "parents.jsonl.gz")
    for row, (_, offer) in zip(rows, expected, strict=True):
        if dict(row, worlds=[]) != offer:
            raise ValueError("Archived relic mismatch")
    result = fit(rows, repeats)
    (output / "relic_scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["offers"], result["differences"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--batch", type=positive, default=512)
    parser.add_argument("--repeats", type=positive, default=2)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.seed = 681202
    if args.fit:
        fit_file(args.output, args.repeats)
        return
    torch.set_num_threads(1)
    sim = Simulator(args)
    stream = forks(sim.game.schema, args.output / "parents.jsonl.gz", args.repeats)
    simulate(sim, stream, args.output / "relics.jsonl.gz")


if __name__ == "__main__":
    main()
