"""After a game, change one reward at a time and let the same planner play to the end."""

import argparse
import csv
import sys
from pathlib import Path

import torch

from scripts.silent_double import seed_text
from scripts.silent_forecast import Pilot, Run, Runner
from scripts.silent_reward_report import archived


def alternatives(row):
    return [
        (e, k)
        for e in row.get("rewards", [])
        if e["prior"] != e["pick"]
        for k in range(len(e["choices"]))
    ]


@torch.inference_mode()
def continue_games(row):
    """Only the prefix and the action under test enter each new game."""
    jobs = alternatives(row)
    if not jobs:
        return []
    pilot = Pilot(80, row["variant"], swap=row["swap"])
    runner = Runner(pilot, row["trials"])
    for i, (e, k) in enumerate(jobs):
        step = e["step"]
        run = Run(i, int(row["game_seed"]), row["actions"][:step])
        previous = [f for f in row["forecasts"] if f["step"] < step]
        if previous:
            last = previous[-1]
            run.previous = (last["floor"], last["turn"])
        runner.ready.append((run.snapshot(), e["choices"][k], run))
    return sorted(runner.play(()), key=lambda r: r["index"])


def summarize(row, games):
    for i, ((e, k), game) in enumerate(zip(alternatives(row), games, strict=True)):
        step = e["step"]
        if (
            game["index"] != i
            or game["game_seed"] != row["game_seed"]
            or game["actions"][:step] != row["actions"][:step]
            or game["actions"][step] != e["choices"][k]
        ):
            raise ValueError("Mismatched reward intervention")
        if k == e["pick"] and any(
            game[key] != row[key] for key in ("actions", "floor", "hp", "heart_killed")
        ):
            raise ValueError("Original choice failed to reproduce the recorded game")
        yield (
            seed_text(row["game_seed"]),
            row["variant"],
            step,
            e["floor"],
            e["cards"][k],
            int(k == e["prior"]),
            int(k == e["pick"]),
            game["floor"],
            game["hp"],
            game["heart_killed"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--index", type=int, help="Index in the recording (default first)")
    args = p.parse_args()
    torch.set_num_threads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "seed",
            "mode",
            "step",
            "floor",
            "card",
            "prior",
            "picked",
            "end_floor",
            "hp",
            "heart_killed",
        ]
    )
    for row in archived([args.recording], args.index):
        out.writerows(summarize(row, continue_games(row)))


if __name__ == "__main__":
    main()
