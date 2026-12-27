"""Look for additional witnesses with different priorities in the recorded world only."""

import argparse
import gzip
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_coverage import sources
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.review import restore

# HP, persistent effects, incoming damage, energy, reserve slots for different hands.
PROFILES = {
    "defend": (12, 1.35, 5.0, 25, False),
    "rush": (2.0, 0.8, 1.0, 22, False),
    "setup": (6.0, 2.4, 3.0, 33, True),
    "hands": (5.5, 1.0, 2.0, 19, True),
    "cautious": (18, 1.8, 9.0, 30, True),
}


class Rescore(HeartBeam):
    def __init__(self, game, profile):
        super().__init__(game, "deep")
        self.hp, self.persistent, self.risk, self.energy, self.spread = PROFILES[profile]

    def _values(self, out):
        state = out["scalars"]
        base, partial, incoming = super()._values(out)
        effects = base - 5.5 * state[:, 4] + out["monsters"][:, 0, 3]
        change = (self.hp - 5.5) * state[:, 4] + (self.persistent - 1) * effects
        partial += change + (self.energy - 19) * np.minimum(state[:, 7], 9)
        partial -= (self.risk - 2) * np.minimum(incoming, state[:, 4] + 8)
        return base + change, partial, incoming

    def _bucket(self, out, value):
        # Both keys are for ranking only. Neither can be used to certify a loss.
        base = super()._bucket(out, value)
        if not self.spread:
            return base
        s = out["scalars"]
        hand = out["cards"][:, :10]
        cards = np.where(hand[:, :, 1] == 1, hand[:, :, 0], 0).astype(np.int64)
        group = ((cards * cards).sum(1) * 127 + s[:, 13]) * 8 + s[:, 61]
        return np.column_stack((base, group))


class AlternateLines(RecordedLines):
    def __init__(self, game, profile):
        super().__init__(game, width=72, carry=36, depth=20)
        self.rank = Rescore(game, profile)

    @staticmethod
    def distinct(scores, keys, width):
        if keys.ndim == 1:
            return RecordedLines.distinct(scores, keys, width)
        order = RecordedLines.distinct(scores, keys[:, 0], len(scores))
        if len(order) <= width:
            return order
        # Reserve half of the slots for the original ranking. Fill the rest with different
        # hands, then the best remaining scores if too few hands were available.
        _, first = np.unique(keys[order, 1], return_index=True)
        reserve = width // 2
        rank = np.arange(len(order))
        priority = np.full(len(order), 2)
        priority[first] = 1
        priority[:reserve] = 0
        chosen = np.lexsort((rank, priority))[:width]
        return order[np.sort(chosen)]


def search(job):
    panel, source = job
    entry = study.entrance(source)
    restore(study.game, entry)
    attempts = []
    for profile in PROFILES:
        beam = AlternateLines(study.game, profile)
        witness = beam.finish(turns=16)
        if beam.invalid or study.game.env.pool_live:
            raise ValueError("Invalid simulation")
        attempts.append([profile, beam.nodes, beam.last_turn])
        if witness:
            if not replay(study.game, entry, witness, profile)[0]:
                raise ValueError("Invalid alternate victory")
            break
    return {
        "seed": source["seed"],
        "panel": panel,
        "attempts": attempts,
        "actions": witness,
    }


def open_sources(root):
    trees = records(root / "trees.jsonl.gz")
    for panel, row in sources():
        if row["seed"] in trees and trees.pop(row["seed"])["status"] == "open":
            yield panel, row
    if trees:
        raise ValueError("Unknown initial seed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=study.ROOT / "paths.jsonl.gz")
    args = p.parse_args()
    jobs = list(open_sources(args.root))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    start = time.perf_counter()
    wins = Counter()
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for i, row in enumerate(pool.map(search, jobs), 1):
            if row["actions"]:
                wins[row["attempts"][-1][0]] += 1
            print(json.dumps(row, separators=(",", ":")), file=f)
            if i % 32 == 0 or i == len(jobs):
                print(
                    i,
                    sum(wins.values()),
                    dict(wins),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
