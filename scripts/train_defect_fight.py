"""Estimate the costs of an A20 Defect fight from replayed turn starts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games
from sts_env.replay import OK, UNFINISHED
from torch.nn import functional as F

from scripts.defect_city import match_offers, read
from scripts.defect_endgame import SOURCE
from scripts.train_city import fold_of
from stsbot.a20.defect_fight import FightCost, FightState
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import VERB


def games(directory):
    rows = read(directory / "parents.jsonl.gz")
    groups = match_offers(rows, read(directory / "trials.jsonl.gz"), 20)
    for r in rows:
        yield r["game_seed"], [], r["actions"], r["outcome"]
    for g in groups:
        for b in g["branches"]:
            yield g["game_seed"], g["actions"], [b["action"], *b["actions"]], b["outcome"]


def labels(st, actions, features, schema):
    """Use the first decision after combat for HP. Never charge the next encounter."""
    s = features.s
    kind = st[:, s["decision_kind"]]
    combat = kind == schema.code("decision_kind", "COMBAT_TURN")
    turns = st[:, s["turn"]]
    floor = st[:, s["floor"]]
    hp = st[:, s["hp"]].astype(np.float32)
    used = np.r_[0, np.cumsum(VERB[actions] == "USE_POTION")]
    rows = np.flatnonzero(combat)
    if not len(rows):
        return
    next_screen = np.r_[np.flatnonzero(turns == 0), len(st)]
    # A card choice or a hand selection within a turn is part of the same fight.
    boundaries = np.flatnonzero((np.diff(floor[rows]) != 0) | (np.diff(turns[rows]) < 0)) + 1
    for battle in np.split(rows, boundaries):
        if st[battle[0], s["room_kind"]] == features.boss or st[battle[0], s["act"]] > 3:
            continue
        starts = battle[np.r_[True, np.diff(turns[battle]) > 0]]
        end = next_screen[np.searchsorted(next_screen, battle[-1], side="right")]
        if end < len(st) and floor[end] > floor[battle[-1]] + 1:
            raise ValueError("Missing post-combat decision")
        dead = end == len(st)
        after = 0 if dead else hp[end]
        next_hp = np.r_[hp[starts[1:]], after]
        values = np.column_stack(
            (
                (hp[starts] - after) / 20,
                np.full(len(starts), dead),
                used[end] - used[starts],
                (hp[starts] - next_hp) / 10,
                (turns[battle[-1]] - turns[starts]) / 4,
            )
        )
        yield starts, values


def samples(records, batch=24):
    schema = Runs(1, 0, character="defect").schema
    encode = FightState(schema)
    config = config_for("defect")
    for i in range(0, len(records), batch):
        items = records[i : i + batch]
        seeds, prefix, moves, outcomes = zip(*items, strict=True)
        offsets = np.cumsum([0, *map(len, moves)])
        obs = schema.alloc_rows(int(offsets[-1]), ("mask", "relics", *encode.tables))
        actions = [a for row in moves for a in row]
        info = replay_games(
            config,
            seeds,
            actions,
            offsets,
            None,
            obs,
            num_threads=3,
            prefix=[a for row in prefix for a in row],
            prefix_offsets=np.cumsum([0, *map(len, prefix)]),
        )
        if (
            not np.array_equal(info["t"], np.diff(offsets))
            or info["truncated"].any()
            or not np.isin(info["status"], [OK, UNFINISHED]).all()
            or not obs["mask"][np.arange(len(actions)), actions].all()
        ):
            raise ValueError("Invalid Defect combat replay")
        rows, targets, owners = [], [], []
        for j, seed in enumerate(seeds):
            outcome = (
                schema.enums["outcome"][info["outcome"][j]] if info["terminated"][j] else "ADVANCE"
            )
            if outcome != outcomes[j]:
                raise ValueError("Incorrect terminal label")
            start, stop = offsets[j : j + 2]
            st = obs["scalars"][start:stop]
            for ix, y in labels(st, moves[j], encode, schema):
                rows.extend(start + ix)
                targets.extend(y)
                owners.extend([seed] * len(ix))
        if rows:
            yield (
                encode(obs, np.asarray(rows)).astype(np.float16),
                np.asarray(targets, np.float32),
                np.asarray(owners, np.int64),
            )


def dataset(records):
    xs, ys, owners = [], [], []
    for i, (x, y, seed) in enumerate(samples(records)):
        if i % 40 == 0:
            print(i, len(x), x.shape[1], flush=True)
        xs.append(x)
        ys.append(y)
        owners.append(seed)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(owners)


def fit(data, output, device, epochs=18):
    x, y, seeds = data
    split = np.array([fold_of(int(seed)) for seed in seeds])
    torch.manual_seed(672302)
    fit_rows = np.flatnonzero(split == "fit")
    # Prune rare columns on training data only.
    active = x[fit_rows[::5]].astype(np.float32).std(0) > 0.015
    keys = np.flatnonzero(active)
    print("Inputs", x.shape, len(keys), "outputs", y.mean(0), flush=True)
    xx = torch.as_tensor(np.ascontiguousarray(x[:, keys]), device=device, dtype=torch.float32)
    yy = torch.as_tensor(y, device=device)
    subsets = {}
    for fold in ("fit", "dev", "test"):
        take = split == fold
        print(fold, len(np.unique(seeds[take])), take.sum(), "turns", flush=True)
        subsets[fold] = torch.as_tensor(np.flatnonzero(take), device=device)
    model = FightCost(keys).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)

    def loss(p, t):
        return (
            F.mse_loss(p[:, 0], t[:, 0])
            + 0.8 * F.binary_cross_entropy_with_logits(p[:, 1], t[:, 1])
            + 0.15 * F.mse_loss(p[:, 2], t[:, 2])
            + 0.35 * F.mse_loss(p[:, 3], t[:, 3])
            + 0.20 * F.mse_loss(p[:, 4], t[:, 4])
        )

    @torch.no_grad()
    def score(net, indices):
        net.eval()
        p = torch.cat([net.net(xx[b]) for b in indices.split(8192)])
        t = yy[indices]
        mae = (p[:, 0] - t[:, 0]).abs().mean() * 20
        brier = (p[:, 1].sigmoid() - t[:, 1]).square().mean()
        return [float(loss(p, t)), float(mae), float(brier)]

    best = np.inf
    it = subsets["fit"]
    for epoch in range(epochs):
        model.train()
        for block in it[torch.randperm(len(it), device=device)].split(1024):
            opt.zero_grad(set_to_none=True)
            loss(model.net(xx[block]), yy[block]).backward()
            opt.step()
        scheduler.step()
        metrics = score(model, subsets["dev"])
        if metrics[0] < best:
            best = metrics[0]
            model.save(output)
            print(f"Epoch {epoch + 1} dev loss, HP MAE, Brier", metrics, flush=True)
    print("Test", score(FightCost.load(output).to(device), subsets["test"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    records = list(games(args.directory))
    print("Records", len(records), flush=True)
    fit(dataset(records), args.output, args.device)


if __name__ == "__main__":
    main()
