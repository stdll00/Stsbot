"""Train a two-fight value function on keyed Defect or Watcher training starts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, train_seed
from sts_env._native import EnvEpisode
from torch.nn import functional as F

from scripts.mixed_city import fresh_entrances, training_seeds
from scripts.model_versions import MODELS
from scripts.seed_audit import read_rows
from scripts.train_city import balanced_weights, fold_of
from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.long_train import device_batch, dump
from stsbot.a20.student import Student

REPEATS = {"defect": 24, "watcher": 6}
FOLDS = ("fit", "dev", "test")


def parents(root):
    """Keep every branch of a given Neow start in one split, including resamples."""
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    hero = plan["hero"]
    if (
        hero not in REPEATS
        or plan["sha256"] != hashlib.sha256(MODELS[hero].read_bytes()).hexdigest()
    ):
        raise ValueError("Unexpected double boss policy")
    pool = []
    seen = set()
    for source in ("previous", "fresh"):
        for row in read_rows(root / f"{source}.jsonl.gz"):
            seed = row["seed"]
            if seed in seen or seed & EVAL_BIT or row["fold"] != fold_of(seed):
                raise ValueError("Duplicate, misassigned or non-training parent")
            if source == "fresh" and (
                not 0 <= row["index"] < plan["starts"]
                or seed != train_seed(plan["master"], 0, row["index"])
            ):
                raise ValueError("Unexpected new training start")
            seen.add(seed)
            pool.append(row)
    return plan, pool


def entrance(hero, row):
    ep = EnvEpisode(config_for(hero), row["seed"])
    for a in row["actions"][:-1]:
        if ep.step(a):
            raise ValueError("Early terminal in training prefix")
    return ep, row["actions"][-1]


@torch.inference_mode()
def collect(root, device, width=384):
    plan, rows = parents(root)
    hero = plan["hero"]
    pool = [entrance(hero, row) for row in rows]
    rng = np.random.default_rng(plan["master"])
    # Resample before entering the room. Initial hands and subsequent draws can vary.
    jobs = [
        (int(i), int(rng.integers(1, EVAL_BIT)))
        for _ in range(REPEATS[hero])
        for i in rng.permutation(len(rows))
    ]
    width = min(width, len(jobs))
    game = Runs(width, 8021, character=hero, threads=2)
    model = Student.load(MODELS[hero], hero).to(device).eval()
    encode = model.encoder(game.schema)
    features = TurnFeatures(game.schema)
    combat = game.schema.code("decision_kind", "COMBAT_TURN")
    victory = game.schema.code("outcome", "VICTORY")
    outcome = game.schema.col("ep_stats", "outcome")
    s = features.s
    index = np.arange(width)
    prev = np.zeros(width, int)
    results = np.zeros((len(jobs), 4), dtype=np.int16)
    states, labels = [], []

    def restart(i):
        parent, seed = jobs[index[i]]
        template, move = pool[parent]
        ep = template.copy()
        ep.determinize(seed)
        if ep.step(move):
            raise ValueError("Early terminal in training branch")
        obs = ep.observation()
        if obs["scalars"][0, s["floor"]] != 50:
            raise ValueError("Expected first Act III boss")
        game.env.load_episode(i, ep)
        current = game.observe()
        for key, table in obs.items():
            current[key][i] = table[0]
        prev[i] = 0

    for i in range(width):
        restart(i)
    cursor = width
    while (active := index < len(jobs)).any():
        obs = game.observe()
        state = obs["scalars"]
        floor = state[:, s["floor"]]
        if (game.env.episode_seeds()[active] & np.uint64(EVAL_BIT)).any() or not np.isin(
            floor[active], (50, 51)
        ).all():
            raise ValueError(
                f"Unexpected training episode {np.unique(floor[active])}, {game.env.episode_seeds()[active].max()}"
            )
        stamp = floor * 1000 + state[:, s["turn"]]
        fresh = np.flatnonzero(active & (stamp != prev) & (state[:, s["decision_kind"]] == combat))
        if len(fresh):
            states.append(features(obs, fresh).astype(np.float16))
            labels.append(np.column_stack([index[fresh], floor[fresh]]))
            prev[fresh] = stamp[fresh]
        view = obs if active.all() else {k: v[active] for k, v in obs.items()}
        batch = device_batch(encode(view), device)
        actions = obs["mask"].argmax(1)
        actions[active] = (
            batch.actions.gather(1, model(batch)[0].argmax(1, keepdim=True)).flatten().cpu().numpy()
        )
        out = game.step(actions)
        ended = out["terminated"] > 0
        # The engine may ask for a follow-up choice after combat. Credit a clear
        # only on transition into the next encounter or an Act III victory.
        passed = ~ended & (out["scalars"][:, s["floor"]] > floor)
        cleared = active & (passed | (ended & (out["ep_stats"][:, outcome] == victory)))
        for i in np.flatnonzero(cleared):
            col = 0 if floor[i] == 50 else 2
            hp = int(state[i, s["hp"]] if ended[i] else out["scalars"][i, s["hp"]])
            results[index[i], col : col + 2] = [1, hp]
        done = active & (ended | (cleared & (floor == 51)))
        for i in np.flatnonzero(done):
            index[i] = cursor
            cursor += 1
            if index[i] < len(jobs):
                restart(i)
                if cursor % 1000 == 0:
                    print(hero, cursor, len(jobs), flush=True)
    ids, floors = np.concatenate(labels).T
    seeds = np.asarray([rows[i]["seed"] for i, _ in jobs], np.int64)
    if (results[:, 2] > results[:, 0]).any() or len(np.unique(ids)) != len(jobs):
        raise ValueError("Incomplete double boss outcomes")
    print(hero, len(rows), len(jobs), len(ids), results.sum(0), flush=True)
    np.savez_compressed(
        root / "turns.npz",
        x=np.concatenate(states),
        floor=floors,
        parent=seeds[ids],
        y=results[ids],
    )


def fit(root, device, epochs=20):
    plan, rows = parents(root)
    torch.manual_seed(108623)
    with np.load(root / "turns.npz") as data:
        x = data["x"]
        floors = data["floor"]
        seeds = data["parent"]
        won, hp, second, hp2 = data["y"].T
    if set(seeds) != {r["seed"] for r in rows} or not np.isin(floors, (50, 51)).all():
        raise ValueError("Unexpected parent or floor")
    split = np.array([fold_of(int(p)) for p in seeds])
    y = np.column_stack(
        (
            np.where(floors == 50, won, second),
            np.where(floors == 50, hp, hp2).clip(0, 80) / 80,
            second,
        )
    )
    # Only fit rows determine the feature set. A long fight must not count as
    # multiple independent parents when weighting the loss.
    train = x[split == "fit"]
    columns = np.flatnonzero(train.max(0) != train.min(0))
    model = TurnValue(columns).to(device)

    def samples(fold):
        sel = split == fold
        weights = balanced_weights([seeds[sel]])
        return [
            torch.as_tensor(a, device=device, dtype=torch.float32)
            for a in (x[sel][:, columns], y[sel], weights)
        ]

    xt, yt, wt = samples("fit")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, fused=device == "cuda")
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    scale = yt.new_tensor([1, 1.3, 0.85])
    path = root / "double.npz"

    @torch.inference_mode()
    def measure(net, values):
        vx, vy, vw = values
        net.eval()
        pred = torch.cat([net.net(b).sigmoid() for b in vx.split(4096)])
        return ((pred - vy).square() * vw[:, None]).mean(0).tolist()

    validation = samples("dev")
    history = []
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(xt), device=device).split(1024):
            loss = F.binary_cross_entropy_with_logits(
                model.net(xt[ix]), yt[ix], weight=wt[ix, None] * scale
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        decay.step()
        mse = measure(model, validation)
        score = float(np.dot(mse, [1, 1.3, 0.85]))
        history.append({"epoch": epoch + 1, "mse": mse, "score": score})
        if score < best:
            best = score
            model.save(path)
    test = measure(TurnValue.load(path).to(device), samples("test"))
    metrics = {
        "hero": plan["hero"],
        "parents": {f: sum(r["fold"] == f for r in rows) for f in FOLDS},
        "worlds": len(rows) * REPEATS[plan["hero"]],
        "turns": len(seeds),
        "history": history,
        "best": best,
        "test": test,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    dump(root / "fit.json", metrics)
    print(plan["hero"], metrics["parents"], best, test, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--generate", action="store_true", help="Recreate training starts using plan.json"
    )
    args = p.parse_args()
    root = args.root
    torch.set_num_threads(1)
    if args.generate:
        plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
        seeds = training_seeds(plan["hero"], plan["master"], plan["starts"])
        with gzip.open(root / "fresh.jsonl.gz", "xt") as stream:
            for r in fresh_entrances(plan["hero"], seeds, args.device, width=384, target=50):
                stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    collect(root, args.device)
    fit(root, args.device)


if __name__ == "__main__":
    main()
