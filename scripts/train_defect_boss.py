"""Fit an Act 1 combat value from the matched Defect card rollouts."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games, train_seed
from sts_env.replay import OK, UNFINISHED
from torch.nn import functional as F

from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.environment import Runs, config_for


def examples(path, batch_size=128):
    schema = Runs(1, 0, character="defect").schema
    features = TurnFeatures(schema)
    config = config_for("defect")
    config["sts"]["free_kill"] = False
    with gzip.open(path, "rt") as stream:
        games = []
        for line in stream:
            group = json.loads(line)
            seed = group["game_seed"]
            if group["ascension"] != 20 or train_seed(group["seed"], 0, group["index"]) != seed:
                raise ValueError("Expected A20 train seeds")
            for b in group["branches"]:
                games.append((seed, group["actions"] + b["actions"], b["clear"]))
    combat = schema.code("decision_kind", "COMBAT_TURN")
    boss = schema.code("room_symbol", "BOSS")
    s = features.s
    for start in range(0, len(games), batch_size):
        batch = games[start : start + batch_size]
        offsets = np.cumsum([0] + [len(a) for _, a, _ in batch])
        args = (
            config,
            [seed for seed, _, _ in batch],
            [a for _, actions, _ in batch for a in actions],
            offsets,
        )
        obs = schema.alloc_rows(offsets[-1], ("scalars", "mask"))
        result = replay_games(*args, None, obs, num_threads=6)
        if not np.isin(result["status"], [UNFINISHED, OK]).all() or result["truncated"].any():
            raise ValueError("Invalid training replay")
        state = obs["scalars"]
        turns = state[:, s["turn"]]
        fight = (
            (state[:, s["act"]] == 1)
            & (state[:, s["room_kind"]] == boss)
            & (state[:, s["decision_kind"]] == combat)
        )
        first = fight & ((turns != np.roll(turns, 1)) | ~np.roll(fight, 1))
        owner = np.repeat(np.arange(len(batch)), np.diff(offsets))
        won = result["status"] == UNFINISHED
        if (
            not np.array_equal(won, [clear for _, _, clear in batch])
            or not (state[offsets[1:] - 1, s["floor"]][won] == 17).all()
        ):
            raise ValueError("Expected verified Act 1 records ending at the transition")
        hp = state[offsets[1:] - 1, s["hp"]] * won
        # Select only the first decision of each turn. Preserve the last
        # observation on losses for the fraction of enemy HP remaining.
        want = first.copy()
        want[offsets[1:] - 1] = True
        full = schema.alloc_rows(int(want.sum()), ("mask", "relics", *features.tables))
        replay_games(*args, want, full, num_threads=6)
        end = np.cumsum(want)[offsets[1:] - 1] - 1
        left = full["monsters"][end, :, features.m["hp"]].sum(1) * (~won)
        targets = np.column_stack((won, hp / 70, np.minimum(left / 150, 1))).astype(np.float32)
        yield features(full, np.flatnonzero(first[want])), targets[owner[first]]


def train(path, output, epochs=12):
    torch.set_num_threads(4)
    torch.manual_seed(9301)
    xs, ys = zip(*examples(path))
    x = torch.from_numpy(np.concatenate(xs))
    y = torch.from_numpy(np.concatenate(ys))
    model = TurnValue(torch.where((x != 0).sum(0) >= 60)[0])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    print(len(x), len(model.columns), flush=True)
    for epoch in range(epochs):
        total = 0
        for idx in torch.randperm(len(x)).split(512):
            pred = model(x[idx])
            loss = F.binary_cross_entropy_with_logits(pred[:, 0], y[idx, 0]) + 4 * F.mse_loss(
                pred[:, 1:], y[idx, 1:]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(epoch, round(total / len(x), 5), flush=True)
    model.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("experiments/defect-act1/credit.jsonl.gz")
    )
    parser.add_argument("--output", type=Path, default=Path("models/a20/defect/act1-boss.npz"))
    args = parser.parse_args()
    train(args.input, args.output)
