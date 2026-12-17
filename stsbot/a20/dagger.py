"""Time-bounded DAgger training on states visited by the transfer student."""

import argparse
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, train_seed

from ..cli import positive, seed_value
from . import teacher
from .backbone import Backbone
from .characters import DEFAULT
from .environment import CONFIG, Runs
from .transfer import PolicyHead, stack_examples, validate
from .transfer_data import pack_choices


def _init(root, character):
    global encoder
    teacher._load(root, character)
    encoder = Backbone(root, character)


def _sample(task):
    path, seed, character = task
    if seed & EVAL_BIT:
        raise ValueError("Evaluation seeds are reserved")
    policy = PolicyHead.load(path, character)
    game = Runs(1, seed, [seed], character)
    screen = game.schema.col("scalars", "decision_kind")
    rows = []
    for _ in range(CONFIG["decision_cap"]):
        obs = {k: v[0] for k, v in game.observe().items()}
        ids = np.flatnonzero(obs["mask"])
        if len(ids) == 1:
            action = int(ids[0])
        else:
            kind = int(obs["scalars"][screen])
            ids, context, moves = encoder(obs)
            action = policy.pick(kind, context, moves, ids)
            logits = teacher.net.logits(obs, obs["mask"])
            rows.append((ids, context, moves, kind, logits, teacher.greedy(logits)))
        if game.step([action])["terminated"][0]:
            game.result(0)
            return pack_choices(rows)
    raise RuntimeError("Student exceeded decision cap")


def update(model, optimizer, data):
    for idx in torch.randperm(len(data.owner)).split(2048):
        decisions = data.owner[idx]
        weights = model(data.screen[decisions], data.context[decisions])
        predicted = (weights * data.moves[idx]).sum(1)
        loss = (predicted - data.scores[idx]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


def save(model, path, character):
    temp = path.with_suffix(".tmp")
    model.save(temp, character)
    temp.replace(path)


def train(root, source, output, seconds, workers, seed, character=DEFAULT):
    teacher.prepare(root, character)
    torch.manual_seed(seed)
    model = PolicyHead.load(source, character).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    output.mkdir(parents=True, exist_ok=False)
    latest = output / "latest.npz"
    best = output / "best.npz"
    # Keep a bounded window of student trajectories and a fixed disjoint validation set.
    history = deque(maxlen=32)
    start = time.monotonic()
    count = 0
    seen = set()

    def sample(pool, path, split, offset, n):
        seeds = [int(train_seed(seed, split, i)) for i in range(offset, offset + n)]
        if len(set(seeds)) != n or seen.intersection(seeds):
            raise ValueError("Repeated training or validation seed")
        seen.update(seeds)
        return pool.map(_sample, [(path, s, character) for s in seeds])

    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(root, character)
    ) as pool:
        validation = stack_examples(list(sample(pool, source, 1, 0, 8)))
        baseline = high = validate(model, validation)
        save(model, best, character)
        while not count or time.monotonic() - start < seconds:
            history.extend(sample(pool, latest if count else source, 0, count, workers))
            count += workers
            update(model, optimizer, stack_examples(history))
            save(model, latest, character)
            score = validate(model, validation)
            if score > high:
                high = score
                save(model, best, character)
            metrics = {
                "character": character,
                "seed": seed,
                "training_runs": count,
                "validation_runs": 8,
                "validation_choices": len(validation.chosen),
                "initial_agreement": baseline,
                "latest_agreement": score,
                "best_agreement": high,
                "elapsed_seconds": round(time.monotonic() - start, 2),
            }
            print(json.dumps(metrics), flush=True)
    (output / "final.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument("--model", type=Path, default=Path("models/a20/transfer.npz"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", type=positive, default=18000)
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--seed", type=seed_value, default=8501)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.teacher, args.model, args.output, args.seconds, args.workers, args.seed)


if __name__ == "__main__":
    main()
