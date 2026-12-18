"""Measure one additional PPO run alongside an existing job without changing its files."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.long_train import Trainer, awake
from stsbot.cli import positive, seed_value


def bench(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.manual_seed(args.seed)
    args.output.mkdir(exist_ok=False, parents=True)
    trainer = Trainer(args.character, args.output, args.seed, 512, 4, args.horizon)
    times = Counter()

    def timed(name, fn):
        def wrapper(*a, **kw):
            start = time.perf_counter()
            result = fn(*a, **kw)
            times[name] += time.perf_counter() - start
            return result

        return wrapper

    trainer.encode = timed("features", trainer.encode)
    trainer.games.step = timed("engine", trainer.games.step)
    trainer.rollout = timed("rollout", trainer.rollout)
    start = time.monotonic()
    with (args.output / "progress.jsonl").open("w") as f:
        while True:
            times.clear()
            metrics = trainer.update(min((time.monotonic() - start) / args.seconds, 1))
            metrics.update(times)
            metrics["peak_mib"] = torch.cuda.max_memory_reserved() // 2**20
            print(json.dumps(metrics), file=f, flush=True)
            if trainer.count % 10 == 1:
                print(json.dumps(metrics), flush=True)
            if time.monotonic() - start >= args.seconds:
                trainer.checkpoint(metrics, 1)
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--character", choices=SEARCH_CHARACTERS, default="defect")
    parser.add_argument("--seconds", type=positive, default=180)
    parser.add_argument("--seed", type=seed_value, default=17938)
    parser.add_argument("--horizon", type=positive, default=48)
    parser.add_argument("--fraction", type=float, default=0.16)
    args = parser.parse_args()
    with awake():
        bench(args)
