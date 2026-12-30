"""A20H deck comparison with the same batched battle model on every arm."""

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.silent_forecast import Pilot, Runner, play, write_rows
from stsbot.a20.silent_deck import SilentDeck
from stsbot.cli import positive, seed_value

ARMS = ("control", "draft", "deck")
CHUNK = 1024


class DeckRunner(Runner):
    def __init__(self, batch):
        super().__init__(Pilot(batch, "control"), 4)
        self.deck = SilentDeck(self.game.schema)
        self.changes = defaultdict(list)

    def pause(self, obs, moves):
        # The control pilot never branches. Attach the edit to the run
        # occupying this slot, before committing the proposed move.
        select = np.isin(obs["scalars"][:, self.pilot.rule.kind], self.deck.kinds)
        for i in np.flatnonzero(self.real & select & (obs["mask"].sum(1) > 1)):
            view = {k: v[i] for k, v in obs.items()}
            edit = self.deck.review(view, int(moves[i]))
            if edit is not None:
                run = self.slots[i]
                move = edit["proposal"]
                if not view["mask"][move] or self.pilot.guard.restrict(view, move):
                    raise ValueError("Unsafe deck proposal")
                self.changes[run.index].append(dict(step=len(run.actions), **edit))
                moves[i] = move


@torch.inference_mode()
def collect(job):
    arm, seed, first, n, cache = job
    path = cache / f"{arm}-{first}.jsonl.gz"
    starts = [(i, int(eval_seed(seed, i))) for i in range(first, first + n)]
    if path.exists():
        with gzip.open(path, "rt", encoding="utf8") as f:
            rows = list(map(json.loads, f))
        for (i, game_seed), r in zip(starts, rows, strict=True):
            if (r["index"], r["game_seed"], r["seed"], r["variant"]) != (
                i,
                str(game_seed),
                seed,
                arm,
            ):
                raise ValueError(f"Stale cache: {path}")
        return path
    if arm == "deck":
        runner = DeckRunner(min(192, n))
        rows = sorted(runner.play(starts), key=lambda r: r["index"])
        for r in rows:
            r["deck_edits"] = runner.changes[r["index"]]
    else:
        rows = play(starts, arm)
    if len(rows) != n:
        raise RuntimeError("Incomplete run")
    for r in rows:
        r.update(variant=arm, character="silent", seed=seed)
    write_rows(path, rows)
    print(arm, first, n, "saved", flush=True)
    return path


def concatenate(paths):
    for path in paths:
        with gzip.open(path, "rt", encoding="utf8") as f:
            yield from map(json.loads, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--count", type=positive, default=4096)
    parser.add_argument("--seed", type=seed_value, default=943273)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for arm in ARMS:
            jobs = [
                (arm, args.seed, i, min(CHUNK, args.count - i), args.cache)
                for i in range(0, args.count, CHUNK)
            ]
            paths = list(pool.map(collect, jobs))
            write_rows(args.output / f"{arm}.jsonl.gz", concatenate(paths))


if __name__ == "__main__":
    main()
