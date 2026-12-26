"""Generate public decision snapshots for distillation, or evaluate a frozen policy."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, train_seed

from scripts.model_versions import MODELS
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.evaluate import SmallPolicy, summarize
from stsbot.a20.keys import KeyGuard
from stsbot.a20.student import Student

ROOT = Path("runs/ooc")
EXPERIMENT = Path("experiments/lainxt")
BATCH = 128
TRAIN = 781623
VALID = 791623
TEST = 801623


def collect(model, start):
    seeds = [int(train_seed(TRAIN, 0, i)) for i in range(start, start + BATCH)]
    games = Runs(BATCH, TRAIN, seeds, model.character)
    policy = SmallPolicy(games, model, "keys")
    active = np.ones(BATCH, dtype=bool)
    rows = []
    kinds = [
        games.schema.code("decision_kind", k) for k in ("CARD_REWARD", "CAMPFIRE", "BOSS_RELIC")
    ]
    for _ in range(CONFIG["decision_cap"]):
        obs = games.observe()
        mask = active & np.isin(obs["scalars"][:, 0], kinds)
        if mask.any():
            rows.append(
                dict(
                    index=np.flatnonzero(mask) + start,
                    **{k: obs[k][mask] for k in ("mask", "scalars", "cards", "relics", "options")},
                )
            )
        result = games.step(policy.actions(active)[0])
        for i in np.flatnonzero(active & result["terminated"]):
            games.result(i)
            active[i] = False
        if not active.any():
            return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    raise RuntimeError("incomplete batch")


@torch.inference_mode()
def evaluate_batch(task):
    # Avoid running the neural net on forced moves and auto-reset slots.
    ch, path, seed, offset, n = task
    torch.set_num_threads(1)
    model = Student.load(path, ch)
    seeds = [int(eval_seed(seed, i)) for i in range(offset, offset + n)]
    games = Runs(n, seed, seeds, ch)
    encode = model.encoder(games.schema)
    guard = KeyGuard(games.schema)
    active = np.ones(n, dtype=bool)
    records = []

    def infer(obs):
        x = encode(obs)
        return x.engine_actions(model(x)[0].argmax(1))

    for _ in range(CONFIG["decision_cap"]):
        obs = games.observe()
        actions = obs["mask"].argmax(1)
        choose = active & (obs["mask"].sum(1) > 1)
        if choose.any():
            actions[choose] = infer({k: v[choose] for k, v in obs.items()})
        guard.correct(obs, active, actions, infer)
        result = games.step(actions)
        for i in np.flatnonzero(active & result["terminated"]):
            records.append(dict(index=offset + int(i), game_seed=seeds[i], **games.result(i)))
            active[i] = False
        if not active.any():
            return sorted(records, key=lambda r: r["index"])
    raise RuntimeError("incomplete evaluation")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("character", choices=["silent", "defect", "watcher"])
    p.add_argument("mode", choices=["collect", "valid", "test"])
    p.add_argument("--model", type=Path)
    p.add_argument("--episodes", type=int, default=1024)
    args = p.parse_args()
    torch.set_num_threads(1)
    ch = args.character
    path = args.model or MODELS[ch]
    if args.episodes <= 0:
        p.error("episodes must be positive")
    start = time.monotonic()
    dest = ROOT / ch
    dest.mkdir(parents=True, exist_ok=True)
    if args.mode == "collect":
        if args.model or args.episodes % BATCH:
            p.error("collect needs the base model and whole batches")
        model = Student.load(path, ch)
        for i in range(0, args.episodes, BATCH):
            rows = collect(model, i)
            np.savez_compressed(dest / f"batch-{i}.npz", **rows)
            print(ch, i, len(rows["index"]), round(time.monotonic() - start, 1), flush=True)
    else:
        seed = VALID if args.mode == "valid" else TEST
        from concurrent.futures import ProcessPoolExecutor

        tasks = [
            (ch, path, seed, i, min(256, args.episodes - i)) for i in range(0, args.episodes, 256)
        ]
        with ProcessPoolExecutor(max_workers=min(4, len(tasks))) as pool:
            records = [r for batch in pool.map(evaluate_batch, tasks) for r in batch]
        (dest / f"{args.mode}-{path.stem}.json").write_text(json.dumps(records))
        print(
            ch,
            args.mode,
            path.stem,
            summarize(records),
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
