"""Retrospective Watcher search that scores the hand at its current energy costs."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import hp_band
from scripts.verify_watcher_frontier import check_attempts
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_frontier import Features, Frontier, search
from scripts.watcher_proofs import pending, save
from stsbot.a20.review import V

# Ranking bonuses for effects that are poorly represented by single-hit damage or block.
BONUS = {
    "Vault": 60,
    "WheelKick": 25,
    "Scrawl": 51,
    "CutThroughFate": 21,
    "Tantrum": 28,
    "Omniscience": 70,
    "Fasting2": 39,
    "Wish": 40,
    "FearNoEvil": 21,
    "Eruption": 16,
    "TalkToTheHand": 45,
    "MentalFortress": 35,
    "Crescendo": 17,
    "Vigilance": 12,
    "EmptyFist": 15,
    "EmptyMind": 23,
    "Protect": 15,
    "SpiritShield": 40,
    "Ragnarok": 35,
    "InnerPeace": 21,
    "SashWhip": 19,
    "CrushJoints": 13,
    "DeceiveReality": 21,
    "DevaForm": 39,
    "Miracle": 18,
    "Judgement": 12,
    "Master of Strategy": 32,
}

# Width, hand weight, incoming damage weight, ranking noise, noise stream.
TRIALS = ((224, 1.0, 3.0, 0, 101), (192, 1.35, 6.0, 25, 102), (192, 0.65, 2.5, 45, 103))


class HandRank(Features):
    def __init__(self, game, hand, guard):
        super().__init__(game)
        self.hand, self.guard = hand, guard
        self.tactics = np.zeros(len(V["card"]))
        self.wallop = V["card"].index("Wallop")
        for name, points in BONUS.items():
            self.tactics[V["card"].index(name)] = points

    def options(self, cards, energy, incoming):
        """An optimistic ranking feature. Several cards may require the same energy."""
        ident = cards[:, :, 0]
        cost = cards[:, :, 6]
        damage = cards[:, :, 8].clip(0)
        block = cards[:, :, 10].clip(0) + np.where(ident == self.wallop, damage, 0)
        in_hand = (cards[:, :, 1] == 1) & (cost >= 0)
        affordable = energy[:, None] >= cost
        value = damage + 4.2 * block + self.tactics[ident]
        scale = np.where(affordable, 1.0, 0.25) * np.clip(1.25 - 0.27 * cost, 0.25, 1.25)
        value = (value - 4.0).clip(0) * in_hand * scale
        best = np.sort(value, axis=1)[:, -4:]
        potential = best @ np.array([0.25, 0.5, 0.8, 1.0])
        left = (incoming - (block * in_hand * affordable).sum(1)).clip(0)
        return potential, left

    def _values(self, out):
        base, partial, incoming = super()._values(out)
        s = out["scalars"]
        potential, left = self.options(out["cards"][:, :10], s[:, 7], incoming)
        danger = np.minimum(left, s[:, 4] + 8)
        return (
            base + self.hand * potential - self.guard * danger,
            partial + 0.33 * self.hand * potential - 0.5 * self.guard * danger,
            incoming,
        )


class HandFrontier(Frontier):
    max_children = 16384

    def __init__(self, game, width, hand, guard, noise, stream):
        super().__init__(game, width, noise, stream)
        self.rank = HandRank(game, hand, guard)


def jobs():
    """Only entrances left open after the extra full-tree checks."""
    previous = records(DATA / "restarts.jsonl.gz")
    previous.update(records(DATA / "closing.jsonl.gz"))
    trees = records(DATA / "enumerated.jsonl.gz")
    result = []
    for seed, (panel, source) in pending().items():
        if seed in trees and trees[seed]["status"] != "open":
            continue
        row = previous[seed]
        last = max(row["prior_turn"], max(t for _, t in row["attempts"]))
        result.append((last, panel, source))
    return sorted(result, key=lambda r: (-r[0], r[2]["seed"]))


def solve(job):
    last, panel, row = job
    return {"prior_turn": last, **search((panel, row), TRIALS, HandFrontier)}


def verify(root, *, recompute=False):
    rows = records(root / "hand-value.jsonl.gz")
    groups = json.loads((DATA / "enumerated.json").read_text(encoding="utf8"))["groups"]
    if len(rows) != groups["all"]["open"]:
        raise ValueError("Incomplete hand evaluation")
    study.setup()
    additions = []
    counts = [Counter() for _ in TRIALS]
    trees = records(DATA / "trees.jsonl.gz")
    turns = {}
    for last, panel, source in jobs():
        seed = source["seed"]
        row = rows.pop(seed)
        if row["panel"] != panel or row["prior_turn"] != last:
            raise ValueError("Different search entrance")
        n = check_attempts(row, TRIALS)
        for i, (nodes, _) in enumerate(row["attempts"]):
            counts[i]["starts"] += 1
            counts[i]["nodes"] += nodes
        group = turns.setdefault(str(last), {"n": 0, "wins": 0})
        group["n"] += 1
        if not row["actions"]:
            continue
        if recompute and solve((last, panel, source)) != row:
            raise ValueError("Different winning search")
        entry = study.entrance(source)
        hp = int(entry.observation()["scalars"][0, study.s["hp"]])
        if (
            hp != trees[seed]["hp"]
            or not replay(study.game, entry, row["actions"], "hand-value")[0]
        ):
            raise ValueError("Invalid hand victory")
        counts[n - 1]["wins"] += 1
        group["wins"] += 1
        additions.append(seed)
        for key in ("all", panel, hp_band(hp)):
            groups[key]["open"] -= 1
            groups[key]["wins"] += 1
    if rows:
        raise ValueError("Unexpected fights")
    return {"groups": groups, "new": additions, "passes": counts, "by_prior_turn": turns}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--run", action="store_true", help="Run on all previous open fights")
    p.add_argument("--recompute", action="store_true", help="Also repeat each winning search")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.root or (study.ROOT if args.run else DATA)
    if args.run:
        if args.recompute or args.output:
            p.error("--recompute and --output apply to verification")
        with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
            save(root / "hand-value.jsonl.gz", pool.map(solve, jobs()))
        return
    report = verify(root, recompute=args.recompute)
    if root == DATA and report != json.loads((DATA / "hand-value.json").read_text(encoding="utf8")):
        raise ValueError("Different hand report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
