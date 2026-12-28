"""Search near misses offline, favoring hands and draws used on the saved line."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_late import DrawLines
from scripts.watcher_midturn import jobs as prior_jobs
from scripts.watcher_midturn import path_states
from scripts.watcher_midturn_cap import capacity, quota_starts
from scripts.watcher_proofs import save
from scripts.watcher_tracking import TRACKING, Tracker, frames
from stsbot.a20.review import V, restore
from stsbot.a20.student import LAYOUT
from stsbot.a20.tactics import VERB

# Turns to backtrack from the damage target, width, hand, guard, noise,
# then the weights for matching the guide, preserving HP and dealing damage.
PROFILES = (
    (2, 224, 0.45, 3, 18, 1.3, 1, 0.5),
    (5, 272, 0.6, 4, 10, 2.3, 1.2, 1.5),
    (0, 224, 1.1, 3.5, 31, 0.7, 1.1, 0.6),
    (11, 256, 0.3, 5, 27, 1.25, 2.2, 1.3),
    (3, 320, 0.5, 6, 39, 2.2, 0.7, 0.3),
    (8, 288, 1.25, 2, 45, 0.35, 0.8, 1.65),
    (1, 320, 0.8, 5, 29, 2.1, 1.1, 0.4),
    (4, 352, 0.45, 2.5, 27, 1.5, 1.9, 1.6),
    (0, 384, 0.85, 3.5, 15, 3.5, 1.45, 0.7),
    (7, 336, 0.4, 4.5, 51, 1.05, 1, 0.3),
    (2, 448, 0.25, 4, 12, 1.85, 1.7, 2.3),
    (3, 384, 0.9, 6, 34, 0.8, 2.5, 0.9),
    (5, 416, 0.55, 2, 42, 1.9, 0.45, 1.35),
    (1, 464, 1.15, 3, 53, 0.9, 1.15, 1.7),
)
ROUNDS = (range(6), range(6, len(PROFILES)), range(len(PROFILES), len(PROFILES) + len(TRACKING)))
RETRY_HP = (100, 50)
TURNS = 20
FOCUS = {
    "Ragnarok",
    "Wallop",
    "Vigilance",
    "Indignation",
    "Tantrum",
    "Eruption",
    "Scrawl",
    "WheelKick",
    "SandsOfTime",
    "Vault",
    "CutThroughFate",
    "Omniscience",
    "Fasting2",
    "Wish",
    "Protect",
    "SpiritShield",
    "TalkToTheHand",
    "Meditate",
    "EmptyFist",
    "FearNoEvil",
}


def jobs(fresh=False):
    root = PLAN.parent if fresh else DATA
    prior = records(root / "midturn.jsonl.gz")
    for panel, source, _, _, low in prior_jobs(fresh):
        row = prior.pop(source["seed"])
        if row["low"] != low or row["panel"] != panel:
            raise ValueError("Different guide source")
        if not row["actions"]:
            yield panel, source, row["path"], low
    if prior:
        raise ValueError("Unmatched guide")


@dataclass
class Guide:
    limit: int
    goal: int
    pivot: int
    turns: dict
    hp: np.ndarray
    boss: np.ndarray
    worlds: dict
    weights: np.ndarray


def reference(game, path, states):
    """Read the real hidden order only in this retrospective search."""
    turns, limit, goal, pivot = quota_starts(states)
    # Include observations immediately after the last simulated turn.
    size = TURNS + 2
    if goal >= size or len(states) != len(path) + 1:
        raise ValueError("Incomplete guide")
    needed = np.zeros((size, len(V["card"])))
    held = np.zeros_like(needed)
    hp = np.zeros(size)
    boss = np.zeros(size)
    worlds = defaultdict(list)
    for i, state in enumerate(states):
        obs = state.observation()
        sc = obs["scalars"][0]
        turn = int(sc[study.s["turn"]])
        cards = obs["cards"][0]
        if turns[turn][0] == i:
            hp[turn] = sc[study.s["hp"]]
            boss[turn] = obs["monsters"][0, 0, study.enemy_hp]
            for card in cards[:10]:
                if card[1] == 1:
                    held[turn, card[0]] = 1
        if i < len(path) and VERB[path[i]] == "PLAY":
            code = int(cards[LAYOUT["src_row"][path[i]], 0])
            needed[turn, code] = 1.5 if V["card"][code] in FOCUS else 1
        game.env.load_episode(0, state)
        try:
            roots = game.env.pool_roots([0], None)
            worlds[turn].append(game.env.pool_world_sig(roots)[0, 0].view(np.int64))
        finally:
            game.env.pool_clear()
    weights = 0.65 * held + needed
    weights[1:-1] += 0.25 * needed[2:]
    return Guide(limit, goal, pivot, turns, hp, boss, worlds, weights)


class GuidedLines(DrawLines):
    """Prefer useful parts of a known near miss without forcing its actions."""

    def __init__(self, game, guide, index):
        _, width, hand, guard, noise, *self.coefficients = PROFILES[index]
        super().__init__(game, width, hand, guard, noise, 1501 + index)
        self.guide = guide

    def _rank_wave(self, kids, out, paths, rows, moves):
        value, merit, incoming, keys = super()._rank_wave(kids, out, paths, rows, moves)
        g = self.guide
        match, health, damage = self.coefficients
        s = out["scalars"]
        t = s[:, self.turn].clip(0, len(g.hp) - 1)
        boss = out["monsters"][:, 0, 3]
        hand = out["cards"][:, :10]
        useful = (g.weights[t[:, None], hand[:, :, 0]] * (hand[:, :, 1] == 1)).sum(1)
        same = np.zeros(len(t))
        for k in (self.last_turn, self.last_turn + 1):
            if k in g.worlds:
                # DrawLines puts the simulator's hidden-world signature in column 1.
                same += (t == k) & np.isin(keys[:, 1], g.worlds[k])
        alignment = match * (useful * 14 + same * 65)

        # Estimate a damage shortfall by the guide's last turn. Even with a shortfall
        # the line stays eligible: the player might survive for an extra turn.
        cap = capacity(out)
        missing = np.clip(boss - cap - np.maximum(g.goal - t, 0) * g.limit, 0, 180)
        behind = 2.5 * np.minimum(s[:, 4] - g.hp[t], 0) + 0.34 * np.minimum(0, g.boss[t] - boss)
        gain = np.minimum(g.boss[t] - boss, 70) - missing
        shift = (behind * health + damage * gain) * (t <= g.goal)
        push = (t >= g.goal) & (boss <= cap)
        finish = (
            12 * np.minimum(s[:, 7], 6) - 0.5 * s[:, 6] + 1.5 * np.minimum(incoming, s[:, 4] + 6)
        )
        return (
            value + shift + alignment,
            merit + shift + alignment * 0.26 + push * finish,
            incoming,
            keys,
        )


def start_turn(pivot, index):
    back = (PROFILES + TRACKING)[index][0]
    return max(1, pivot - back)


def attempt(entry, path, low, indices):
    states = path_states(entry, path, low)
    tracking = indices.start >= len(PROFILES)
    if tracking:
        turns, _, _, pivot = quota_starts(states)
        guide = frames(study.game, states)
    else:
        guide = reference(study.game, path, states)
        turns, pivot = guide.turns, guide.pivot
    result = {"attempts": []}
    for index in indices:
        start = start_turn(pivot, index)
        offset = turns[start][0]
        restore(study.game, states[offset].copy())
        if tracking:
            beam = Tracker(study.game, guide, index - len(PROFILES))
        else:
            beam = GuidedLines(study.game, guide, index)
        tail = beam.finish(turns=TURNS, first_turn=start)
        if beam.invalid or study.game.env.pool_live:
            raise ValueError("Incomplete guided search")
        result["attempts"].append([index, start, offset, beam.nodes, beam.last_turn, beam.nearest])
        if tail:
            moves = path[:offset] + tail
            if not replay(study.game, entry, moves, "guided")[0]:
                raise ValueError("Invalid guided victory")
            return result, moves
        if beam.nearest < result.get("improved", low):
            result["nearest"] = path[:offset] + beam.near_path
            result["improved"] = beam.nearest
    return result, []


def solve(job):
    panel, source, path, low = job
    entry = study.entrance(source)
    row = {"seed": source["seed"], "panel": panel, "low": low, "rounds": []}
    for i, indices in enumerate(ROUNDS):
        result, moves = attempt(entry, path, low, indices)
        row["rounds"].append(result)
        if moves:
            break
        if "nearest" in result:
            path, low = result["nearest"], result["improved"]
        if i < len(RETRY_HP) and low > RETRY_HP[i]:
            break
    return {**row, "actions": moves}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    dest = args.output or (ROOT if args.fresh else study.ROOT) / "guided.jsonl.gz"
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(dest, pool.map(solve, jobs(args.fresh)))


if __name__ == "__main__":
    main()
