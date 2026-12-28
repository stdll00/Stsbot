"""Prioritize states resembling an individual decision on a recorded near miss."""

from typing import NamedTuple

import numpy as np

from scripts.watcher_late import DrawLines
from scripts.watcher_midturn_cap import capacity
from scripts.watcher_recorded_lines import RecordedLines

# Turns back, width, hand, guard, noise, alternative diversity, then weights
# for alignment, damage, survival, hand similarity and card RNG alignment.
TRACKING = (
    (20, 384, 0.5, 4, 15, True, 2.0, 1.0, 1.0, 1.0, 1.0),
    (2, 512, 0.6, 5, 22, True, 0.7, 0.7, 2.2, 1.25, 0.45),
    (20, 512, 1.0, 4, 26, False, 1.1, 1.5, 1.0, 0.7, 0.9),
    (6, 544, 0.4, 5, 27, True, 2.9, 0.3, 0.8, 1.4, 0.35),
    (1, 736, 0.45, 4, 0, True, 0.26, 0.55, 0.5, 0.3, 0),
    (8, 640, 0.85, 2, 34, False, 0.45, 1.3, 0.8, 1.0, 0.9),
    (10, 896, 0.65, 3, 43, True, 1.3, 0.8, 1.4, 0.75, 0.6),
    (2, 800, 0.6, 5, 21, True, 1.8, 1.4, 1.8, 1.2, 0.1),
)


def hand_codes(obs):
    """An upgraded card at a different energy cost can change the entire turn."""
    hand = obs["cards"][:, :10].astype(np.int64)
    card = hand[:, :, 0] + 1024 * hand[:, :, 4]
    return (card * 32 + hand[:, :, 6] + 10) * (hand[:, :, 1] == 1)


def traits(obs):
    """A coarse bucket for ranking only. Collisions never justify a forced loss."""
    powers = obs["powers"].astype(np.int64)
    code = (powers[:, :, 0] * 1024 + powers[:, :, 1]) * 1024 + powers[:, :, 2]
    relics = obs["relics"].astype(np.int64)
    pots = obs["potions"][:, :, 1].astype(np.int64)
    return (
        ((code**2 + 123) * code).sum(1) * 1381
        + ((relics[:, :, 0] * 119 + relics[:, :, 1]) * relics[:, :, 0]).sum(1)
        + pots.sum(1)
    )


class Frame(NamedTuple):
    scalars: np.ndarray
    boss: int
    world: np.int64
    hand: np.ndarray
    counters: np.int64
    stream: np.int64


def frames(game, states):
    """Group reference decisions by turn, allowing extra or reordered moves."""
    turns = {}
    env = game.env
    index = env.world_sig_fields.index("cardRandomRng")
    for state in states:
        obs = state.observation()
        s = obs["scalars"][0].astype(np.int64)
        env.load_episode(0, state)
        try:
            roots = env.pool_roots([0], None)
            world = env.pool_world_sig(roots)[0, 0].view(np.int64)
            stream = env.pool_world_sig(roots, detail=True)[0, index].view(np.int64)
        finally:
            env.pool_clear()
        hand = hand_codes(obs)[0]
        frame = Frame(
            s, int(obs["monsters"][0, 0, 3]), world, hand[hand > 0], traits(obs)[0], stream
        )
        turns.setdefault(int(s[9]), []).append(frame)
    return turns


class Tracker(DrawLines):
    def __init__(self, game, turns, index):
        _, width, hand, guard, noise, self.alternative, *self.weights = TRACKING[index]
        super().__init__(game, width, hand, guard, noise, 3101 + index)
        self.frames = turns

    def alignment(self, frames, sc, boss, world, hand, power, rng):
        scale, race, robust, proximity, special = self.weights
        size = hand.astype(bool).sum(1)
        best = np.full(len(sc), -10000.0)
        for ref, hp, order, held, trait, stream in frames:
            matches = np.isin(hand, held).sum(1)
            health = np.clip(sc[:, 4] - ref[4], -45, 10)
            damage = np.clip(hp - boss, -160, 55)
            shield = np.minimum(sc[:, 6] - ref[6], 0)
            score = (
                race * damage
                + robust * (5 * health + 2 * np.maximum(-40, shield))
                + scale
                * (
                    (world == order) * 78
                    + (power == trait) * 26
                    + proximity * (34 * matches - 15 * len(held) - 11 * size)
                    + (sc[:, 61] == ref[61]) * 33
                    - 7 * np.maximum(0, ref[7] - sc[:, 7])
                )
            )
            if special:
                score += special * 70 * (rng == stream)
            best = np.maximum(best, score)
        return best

    def _rank_wave(self, kids, out, paths, rows, moves):
        val, merit, inc, keys = super()._rank_wave(kids, out, paths, rows, moves)
        s = out["scalars"]
        boss = out["monsters"][:, 0, 3]
        hand = hand_codes(out)
        power = traits(out)
        world = keys[:, 1]
        live = out["terminated"] == 0
        fit = np.zeros(len(kids))
        rng = np.zeros(len(kids), dtype=np.int64)
        if self.weights[-1] and live.any():
            env = self.game.env
            index = env.world_sig_fields.index("cardRandomRng")
            rng[live] = env.pool_world_sig(kids[live], detail=True)[:, index].view(np.int64)
        for k in (self.last_turn, self.last_turn + 1):
            if k not in self.frames:
                continue
            where = np.flatnonzero((s[:, self.turn] == k) & live)
            if len(where):
                fit[where] = self.alignment(
                    self.frames[k],
                    s[where],
                    boss[where],
                    world[where],
                    hand[where],
                    power[where],
                    rng[where],
                )
        # Keep distinct HP, block, energy, stance, last card type and play counters.
        h = (hand * (hand * 4139 + 1)).sum(1)
        bucket = (
            (world * 165667 + power * 887 + h * 971 + boss) * 4001 + 100 * capacity(out) + s[:, 4]
        )
        bucket = (bucket * 397 + s[:, 6]) * 137 + s[:, 7]
        bucket = (bucket * 21 + s[:, 61]) * 17 + s[:, 62]
        bucket = bucket * 89 + s[:, 0] * 23 + s[:, 23]
        keys[:, 0] = bucket * 311 + s[:, 10] * 13 + s[:, 11]
        return val + fit, merit + fit, inc, keys

    def distinct(self, scores, keys, width):
        if not self.alternative:
            return super().distinct(scores, keys, width)
        order = RecordedLines.distinct(scores, keys[:, 0], len(keys))
        if len(order) <= width:
            return order
        _, world, state, hp, boss, gap, energy, _, potential = keys[order].T
        base = scores[order]
        ranks = np.arange(len(order), dtype=float)
        for value, label, weight in (
            (base, world, 1.4),
            (base + 5 * hp - 2.5 * np.minimum(gap, hp + 6), state, 1.1),
            (0.15 * base - boss + 9 * energy, state, 1.45),
            (base + 1.3 * potential + 10 * energy, world, 1.9),
        ):
            priority = np.argsort(-value, kind="stable")
            _, unique = np.unique(label[priority], return_index=True)
            at = priority[np.sort(unique)]
            ranks[at] = np.minimum(ranks[at], weight * np.arange(len(at)))
        selected = np.argsort(ranks, kind="stable")[:width]
        return order[np.sort(selected)]
