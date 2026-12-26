"""Rebuild the Silent Act III elite value network from recorded training prefixes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, train_seed, vocab_names
from sts_env._native import EnvEpisode
from torch.nn import functional as F

from scripts.model_versions import ACT3_VALUE
from scripts.model_versions import V1_7_MODELS as MODELS
from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.keys import KeyGuard
from stsbot.a20.long_train import device_batch
from stsbot.a20.student import Student

SOURCE = Path("experiments/browser-v1.5/encounters.jsonl.gz")
WIDTH = 384


def worlds(rows, repeats, shard, shards):
    for j, row in enumerate(rows):
        if row["seed"] & EVAL_BIT or row["fold"] not in ("fit", "dev"):
            raise ValueError("Expected a training or validation prefix")
        ep = EnvEpisode(config_for("silent"), row["seed"])
        for move in row["actions"]:
            if ep.step(move):
                raise ValueError("Prefix already ended")
        for k in range(repeats):
            other = ep.copy()
            other.determinize(int(train_seed(37014372, shard + j * shards, k)))
            yield other, j * repeats + k


@torch.inference_mode()
def collect(folder, device, fold, repeats, shard, shards):
    with gzip.open(SOURCE, "rt") as f:
        rows = [r for r in map(json.loads, f) if r["fold"] == fold][shard::shards]
    games = Runs(WIDTH, 9831, character="silent", threads=3)
    schema = games.schema
    guard = KeyGuard(schema)
    model = Student.load(MODELS["silent"], "silent").to(device)
    model.city = model.guide = None
    model.refine, model.endgame = model.endgame, None
    encode = model.encoder(schema)
    features = TurnFeatures(schema)
    combat = schema.code("decision_kind", "COMBAT_TURN")
    elite_ids = [
        vocab_names()["monster"].index(m) + 1 for m in ("GiantHead", "Nemesis", "Reptomancer")
    ]
    monster = schema.col("monsters", "monster_id")
    health = schema.col("monsters", "hp")

    def infer(obs):
        x = device_batch(encode(obs), device)
        return x.actions.gather(1, model(x)[0].argmax(1, keepdim=True)).flatten().cpu().numpy()

    tasks = worlds(rows, repeats, shard, shards)
    tags = np.full(WIDTH, -1)
    last = np.zeros(WIDTH, dtype=int)
    initial = np.zeros(WIDTH, dtype=int)
    labels = np.zeros((len(rows) * repeats, 4), dtype=np.float32)
    states, owners = [], []
    while True:
        obs = games.observe()
        for i in np.flatnonzero(tags < 0):
            task = next(tasks, None)
            if task is None:
                break
            ep, tags[i] = task
            games.env.load_episode(i, ep)
            # load_episode updates the simulator but not the previously allocated ring.
            for name, value in ep.observation().items():
                obs[name][i] = value[0]
            last[i] = 0
        active = tags >= 0
        if not active.any():
            break
        turns = obs["scalars"][:, guard.s["turn"]]
        ids = obs["monsters"][:, :, monster]
        targets = np.isin(ids, elite_ids)
        left = (obs["monsters"][:, :, health] * targets).sum(1)
        opening = active & (last == 0)
        initial[opening] = left[opening]
        battle = obs["scalars"][:, guard.s["decision_kind"]] == combat
        take = np.flatnonzero(active & battle & (turns > last) & targets.any(1))
        if len(take):
            states.append(features(obs, take).astype(np.float16))
            owners.append(tags[take])
            last[take] = turns[take]
        moves = obs["mask"].argmax(1)
        moves[active] = infer({k: v[active] for k, v in obs.items()})
        guard.correct(obs, active & ~opening, moves, infer)
        ended = games.step(moves)["terminated"].astype(bool)
        after = games.observe()["scalars"]
        done = active & (ended | (after[:, guard.s["turn"]] == 0))
        labels[tags[done]] = np.column_stack(
            (~ended, np.where(ended, 0, after[:, guard.s["hp"]]), np.where(ended, left, 0), initial)
        )[done]
        tags[done] = -1
    if (labels[:, 3] <= 0).any():
        raise ValueError("No target at encounter start")
    who = np.concatenate(owners)
    path = folder / f"elite-{fold}-{shard}.npz"
    np.savez_compressed(
        path,
        x=np.vstack(states),
        y=labels[who],
        parents=np.array([r["seed"] for r in rows], np.uint64)[who // repeats],
        games=len(labels),
        won=int(labels[:, 0].sum()),
    )
    print(path, "turns", len(who), flush=True)


def dataset(folder, device, fold, shards):
    bags = []
    for i in range(shards):
        with np.load(folder / f"elite-{fold}-{i}.npz") as data:
            bags.append(dict(data))
    x = np.concatenate([v["x"] for v in bags]).astype(np.float32)
    w, h, remaining, initial = np.concatenate([v["y"] for v in bags]).T
    parents = np.unique(np.concatenate([v["parents"] for v in bags]))
    with gzip.open(SOURCE, "rt") as stream:
        expected = {r["seed"] for r in map(json.loads, stream) if r["fold"] == fold}
    if set(map(int, parents)) != expected or any(int(p) & EVAL_BIT for p in parents):
        raise ValueError("Wrong parent split")
    y = np.stack([w, (h / 80).clip(0, 1), 1 - (remaining / initial).clip(0, 1)], axis=1)
    stats = {
        "games": sum(int(v["games"]) for v in bags),
        "wins": sum(int(v["won"]) for v in bags),
        "parents": len(parents),
        "states": len(y),
    }
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), stats


def train(folder, device):
    torch.manual_seed(18042893)
    x, y, fit = dataset(folder, device, "fit", 2)
    vx, vy, dev = dataset(folder, device, "dev", 1)
    columns = torch.nonzero(x.amax(0) != x.amin(0)).flatten()
    net = TurnValue(columns).to(device)
    x, vx = (t.index_select(1, columns) for t in (x, vx))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 14, eta_min=0.0001)
    weight = torch.tensor([1.0, 1.2, 0.65], device=device)
    best = float("inf")
    history = []
    stats = {"fit": fit, "dev": dev}
    for epoch in range(1, 15):
        net.train()
        for rows in torch.randperm(len(x), device=device).split(1024):
            loss = F.binary_cross_entropy_with_logits(net.net(x[rows]), y[rows], weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        with torch.inference_mode():
            net.eval()
            score = float(((vy - net.net(vx).sigmoid()).square().mean(0) * weight).sum())
            history.append({"epoch": epoch, "mse": score})
            if score < best:
                best = score
                stats["epoch"] = epoch
                net.save(folder / "elite.npz")
            print(epoch, round(score, 6), flush=True)
    # Training here only replaces the elite network. Keep the independently fitted offer rules.
    with np.load(ACT3_VALUE) as base, np.load(folder / "elite.npz") as network:
        np.savez_compressed(folder / "act3.npz", rules=base["rules"], **dict(network))
    stats.update(history=history, columns=len(columns))
    (folder / "train.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/act3"))
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--reuse", action="store_true", help="Use the existing fit/dev turn caches")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    if not args.reuse:
        for shard in (0, 1):
            collect(args.output, args.device, "fit", 24, shard, 2)
        collect(args.output, args.device, "dev", 12, 0, 1)
    train(args.output, args.device)


if __name__ == "__main__":
    main()
