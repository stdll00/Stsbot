"""Search unsolved Watcher fights with several competing rankings per recorded turn."""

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
from stsbot.a20.review import V, restore


class Features(HeartBeam):
    """Supply a diversity key and separate features for several search priorities."""

    def __init__(self, game):
        super().__init__(game, "deep")
        for key, weight in {
            "EnergyDownPower": -24,
            "Draw Reduction": -8,
            "Energized": 15,
            "Draw Card": 9,
            "FreeAttackPower": 12,
            "NoBlockPower": -18,
            "EndTurnDeath": -1000,
            "Nirvana": 6,
            "Study": 9,
            "Next Turn Block": 5,
        }.items():
            self.weights[0, V["power"].index(key)] = weight

    def _bucket(self, out, value):
        base = super()._bucket(out, value)
        s = out["scalars"]
        hand = out["cards"][:, :10]
        card = np.where(hand[:, :, 1] == 1, hand[:, :, 0], 0).astype(np.int64)
        hand_id = ((card * card).sum(1) * 127 + s[:, 13]) * 8 + s[:, 61]
        hp = s[:, 4]
        heart = out["monsters"][:, 0, 3]
        setup = np.rint(value - 5.5 * hp + heart).astype(np.int64)
        risk = np.clip(s[:, 67] - s[:, 6], 0, hp.clip(0) + 10)
        return np.column_stack(
            [base, hand_id, hp, setup, risk, s[:, 7], s[:, 12], s[:, 13], s[:, 61]]
        )


class Frontier(RecordedLines):
    """Reserve candidates for damage, survival, setup and new hand compositions."""

    max_children = 8192

    def __init__(self, game, width=128, noise=0, stream=0):
        super().__init__(game, width=width, carry=width * 2 // 3, depth=24)
        self.rank = Features(game)
        self.noise = noise
        self.rng = np.random.default_rng(stream)

    def distinct(self, scores, keys, width):
        # Only the original heuristic merges states within a wave. A merge is never a proof.
        order = RecordedLines.distinct(scores, keys[:, 0], len(scores))
        if len(order) <= width:
            return order
        _, hand, hp, setup, risk, energy, size, draw, stance = keys[order].T
        base = scores[order]
        if self.noise:
            base = base + self.rng.normal(0, self.noise, len(order))
        race = base - 4.3 * hp - 0.35 * setup
        guard = base + 9.5 * hp + 0.5 * setup - 4.3 * risk
        build = base + 1.5 * setup + 15 * energy + 7 * size
        # Prefer high ranks in any list, while keeping one excellent candidate per hand.
        priority = np.arange(len(order), dtype=float)
        for scale, values, groups in (
            (1.25, race, hand),
            (1.25, guard, hand),
            (1.25, build, hand),
            (0.6, base, hand),
            (0.95, base, draw * 8 + stance),
        ):
            seq = np.argsort(-values, kind="stable")
            _, first = np.unique(groups[seq], return_index=True)
            ids = seq[np.sort(first)]
            priority[ids] = np.minimum(priority[ids], scale * np.arange(len(ids)))
        chosen = np.argsort(priority, kind="stable")[:width]
        return order[np.sort(chosen)]


TRIALS = ((128, 0, 0), (112, 21, 1), (144, 46, 2))


def search(job):
    panel, row = job
    entry = study.entrance(row)
    restore(study.game, entry)
    attempts = []
    for width, noise, stream in TRIALS:
        beam = Frontier(study.game, width, noise, stream)
        actions = beam.finish(turns=20)
        if beam.invalid or study.game.env.pool_live:
            raise ValueError("Incomplete expansion")
        attempts.append([beam.nodes, beam.last_turn])
        if actions:
            if not replay(study.game, entry, actions, "frontier")[0]:
                raise ValueError("Invalid witness")
            break
    return {"seed": row["seed"], "panel": panel, "attempts": attempts, "actions": actions}


def unresolved():
    previous = records(DATA / "paths.jsonl.gz")
    for panel, row in sources():
        if row["seed"] in previous and not previous.pop(row["seed"])["actions"]:
            yield panel, row
    if previous:
        raise ValueError("Missing archive rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=study.ROOT / "frontier.jsonl.gz")
    args = parser.parse_args()
    jobs = list(unresolved())
    if len(jobs) != 495:
        raise ValueError("Missing unsolved entrance")
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    start = time.perf_counter()
    wins = Counter()
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for i, r in enumerate(pool.map(search, jobs), 1):
            print(json.dumps(r, separators=(",", ":")), file=f)
            if r["actions"]:
                wins[len(r["attempts"])] += 1
            if i % 16 == 0 or i == len(jobs):
                f.flush()
                print(
                    i,
                    sum(wins.values()),
                    dict(wins),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
    tmp.replace(path)


if __name__ == "__main__":
    main()
