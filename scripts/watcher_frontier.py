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
from scripts.watcher_paths import PROFILES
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


class ClosingRank(Features):
    """Fade the profile-specific bonus as the Heart approaches lethal damage."""

    def __init__(self, game, profile):
        super().__init__(game)
        self.hp, self.persistent, self.risk, self.energy, _ = PROFILES[profile]

    def _values(self, out):
        base, partial, incoming = super()._values(out)
        s = out["scalars"]
        boss = out["monsters"][:, 0, 3]
        effects = base - 5.5 * s[:, 4] + boss
        phase = np.clip((boss - 150) / 450, 0, 1)
        change = (self.hp - 5.5) * s[:, 4] + (self.persistent - 1) * effects
        step = (self.energy - 19) * np.minimum(s[:, 7], 9)
        step = step - (self.risk - 2) * np.minimum(incoming, s[:, 4] + 8)
        return base + phase * change, partial + phase * (change + step), incoming


class Closing(Frontier):
    max_children = 16384

    def __init__(self, game, profile, width, noise, stream):
        super().__init__(game, width, noise, stream)
        self.rank = ClosingRank(game, profile)


TRIALS = ((128, 0, 0), (112, 21, 1), (144, 46, 2))
# All streams are fixed. They perturb pruning, never the episode or the order of cards.
RESTARTS = (
    (144, 46, 3),
    (160, 60, 4),
    (176, 32, 5),
    (112, 80, 6),
    (144, 46, 7),
    (176, 65, 8),
    (160, 38, 9),
    (144, 52, 10),
)
CLOSING = (
    ("hands", 256, 0, 11),
    ("hands", 256, 32, 12),
    ("setup", 208, 35, 13),
    ("defend", 192, 35, 14),
    ("rush", 240, 50, 15),
    ("setup", 176, 65, 16),
    ("cautious", 192, 52, 17),
    ("hands", 224, 50, 18),
)


def search(job, trials=TRIALS, beam_type=Frontier):
    panel, row = job
    entry = study.entrance(row)
    restore(study.game, entry)
    attempts = []
    for params in trials:
        beam = beam_type(study.game, *params)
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


def remaining(*, closing=False):
    """Unsolved fights ordered by the furthest turn reached in the preceding searches."""
    rows = records(DATA / ("restarts.jsonl.gz" if closing else "frontier.jsonl.gz"))
    cases = []
    for panel, source in sources():
        row = rows.pop(source["seed"], None)
        if row is not None and not row["actions"]:
            last = max(row.get("prior_turn", 0), max(t for _, t in row["attempts"]))
            if closing and last < 5:
                continue
            cases.append((last, panel, source))
    if rows:
        raise ValueError("Unknown archive entrance")
    return sorted(cases, key=lambda case: -case[0])


def restart(job):
    last, panel, source = job
    return {**search((panel, source), RESTARTS), "prior_turn": last}


def close_fight(job):
    last, panel, source = job
    return {**search((panel, source), CLOSING, Closing), "prior_turn": last}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--restarts", action="store_true", help="Continue from the saved frontier")
    stage.add_argument("--closing", action="store_true", help="Extend fights reaching turn five")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.closing:
        jobs, expected, run, name = remaining(closing=True), 143, close_fight, "closing"
    elif args.restarts:
        jobs, expected, run, name = remaining(), 458, restart, "restarts"
    else:
        jobs, expected, run, name = list(unresolved()), 495, search, "frontier"
    if len(jobs) != expected:
        raise ValueError("Missing unsolved entrance")
    path = args.output or study.ROOT / (name + ".jsonl.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    start = time.perf_counter()
    wins = Counter()
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for i, r in enumerate(pool.map(run, jobs), 1):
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
