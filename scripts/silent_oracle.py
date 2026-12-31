"""Silent A20H: offline full-seed search with a frozen combat actor."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, train_seed

from scripts.model_versions import MODELS
from scripts.silent_ascent import Choices
from scripts.silent_battles import BattleStudent
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_credit import RewardView, recommend
from stsbot.a20.student import Student

ROOT = Path("runs/silent-oracle")
CFG = config_for("silent")
TRAIN, TEST = 918314, 918315


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def seeds(split, count):
    return [
        int(train_seed(TRAIN, i, 0) if split == "train" else eval_seed(TEST, i))
        for i in range(count)
    ]


class Pilot:
    def __init__(self, starts):
        self.game = Runs(len(starts), 2026, starts, "silent", threads=2)
        self.device = "cpu"
        self.actor = Student.load(MODELS["silent"], "silent").eval()
        self.encode = self.actor.encoder(self.game.schema)
        self.student = BattleStudent(self)
        self.rule = Choices(self.game.schema, "wave7", ascension=20)
        self.guard = self.rule.guard
        del self.rule.policies[self.guard.choices["COMBAT_TURN"]]
        self.table = {}
        self.view = RewardView(self.game.schema)

    def moves(self, active):
        obs = self.game.observe()
        moves = obs["mask"].argmax(1)
        many = active & (obs["mask"].sum(1) > 1)
        if many.any():
            moves[many] = self.student({k: v[many] for k, v in obs.items()})
        self.guard.correct(obs, active, moves, self.student)
        for i in np.flatnonzero(many & self.rule.eligible(obs)):
            view = {k: v[i] for k, v in obs.items()}
            moves[i] = self.rule.choose(view, moves[i])
            if self.table:
                offer = self.view.describe(obs, i)
                if offer:
                    moves[i] = recommend(offer, int(moves[i]), self.table)[0]
        return moves


def play(pilot, jobs, stream, *, roots=False):
    """Jobs supply an unedited episode prefix and the next forced move, or a fresh start."""
    game = pilot.game
    n = len(game.observe()["mask"])
    active = np.zeros(n, bool)
    slots = [None] * n
    jobs = iter(jobs)
    start = time.monotonic()
    finished = 0
    while True:
        moves = pilot.moves(active)
        for i in np.flatnonzero(~active):
            job = next(jobs, None)
            if job is None:
                break
            row, world, move = job
            if world is not None:
                game.env.load_episode(i, world)
                moves[i] = move
            elif not roots:
                raise ValueError("Missing branch")
            slots[i] = row
            active[i] = True
        if not active.any():
            break
        if roots and not finished and not slots[0]["actions"]:
            moves = pilot.moves(active)
        for i in np.flatnonzero(active):
            slots[i]["actions"].append(int(moves[i]))
        done = game.step(moves)["terminated"] > 0
        for i in np.flatnonzero(active & done):
            row = slots[i]
            row.update(game.result(i))
            if len(row["actions"]) != row["decisions"]:
                raise ValueError("Unexpected decision count")
            print(json.dumps(row, separators=(",", ":")), file=stream)
            finished += 1
            if finished % 128 == 0:
                stream.flush()
                print(finished, round(time.monotonic() - start, 1), flush=True)
            active[i] = False
    print("finished", finished, round(time.monotonic() - start, 1), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "test", "student"])
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    starts = seeds(args.split, args.count)
    pilot = Pilot(starts)
    if args.split == "student":
        pilot.table = json.loads((args.out / "student.json").read_text(encoding="utf8"))
    tasks = (
        ({"index": i, "seed": str(s), "actions": []}, None, None) for i, s in enumerate(starts)
    )
    with gzip.open(args.out / f"{args.split}.gz", "wt", encoding="utf8") as f:
        play(pilot, tasks, f, roots=True)


if __name__ == "__main__":
    main()
