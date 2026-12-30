"""Public one-turn rescue search and its Watcher deployment rules."""

import numpy as np
from sts_env import vocab_names

from .tactics import VERB

TRIALS = 3
WIDTH = 6
DEPTH = 16
DEATH = -10000
PULSE_TRIALS = 2
PULSE_WIDTH = 4
PULSE_MARGIN = 30
PULSE_HP = 8


def _frontier(groups, merit, block, width=WIDTH):
    """Keep distinct scores within each (first action, sampled world) beam."""
    order = np.lexsort((-merit, groups))
    left, right = order[:-1], order[1:]
    same = (
        (groups[left] == groups[right])
        & (merit[left] == merit[right])
        & (block[left] == block[right])
    )
    order = order[np.r_[True, ~same]]
    _, counts = np.unique(groups[order], return_counts=True)
    rank = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
    return order[rank < width]


def _review_end(actions, prior, values):
    """Require the same opening to beat ending now in every sampled world."""
    gains = values - values[actions == prior]
    eligible = ((gains >= PULSE_MARGIN) & (values > DEATH)).all(axis=1)
    if not eligible.any():
        return prior
    return int(actions[np.where(eligible, values.mean(axis=1), -np.inf).argmax()])


class TurnSearch:
    """Compare complete turns for each first move, replanning after every real action."""

    def __init__(self, game):
        self.env = game.env
        self.nodes = 0
        schema = game.schema
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.monster_hp = schema.col("monsters", "hp")
        self.monster_block = schema.col("monsters", "block")
        self.potion = schema.col("potions", "potion_id")
        self.win = schema.col("events", "combat_won")
        self.calm = schema.code("stance", "CALM")
        self.wrath = schema.code("stance", "WRATH")
        self.allowed = VERB != "DISCARD_POTION"
        # Price effects that persist into the next turn. Owner zero is the player.
        powers = ["", *vocab_names()["power"]]
        self.weights = np.zeros((2, len(powers)))
        player = {
            "Controlled": 10,
            "Adaptation": 34,
            "LikeWaterPower": 5,
            "DevaForm": 40,
            "Strength": 12,
            "Dexterity": 16,
            "EnergyDownPower": -32,
            "Thorns": 19,
            "Buffer": 60,
            "IntangiblePlayer": 150,
            "Mantra": 7,
            "Energized": 16,
            "Plated Armor": 9,
            "Next Turn Block": 5,
            "Draw Card": 6,
        }
        enemy = {"BlockReturnPower": 30, "Weakened": 36, "Vulnerable": 16, "Strength": -20}
        for owner, values in enumerate((player, enemy)):
            for name, weight in values.items():
                self.weights[owner, powers.index(name)] = weight

    def _sample(self, obs, turn, prior, *, review, slot=0):
        actions = np.flatnonzero(obs["mask"] & self.allowed)
        if len(actions) < 2 or prior not in actions:
            return prior
        # The same public resamplings for every legal opening, independent of the run seed.
        trials = PULSE_TRIALS if review else TRIALS
        seeds = 9707533 + 7919 * turn + 104729 * np.arange(trials)
        try:
            roots, failed = self.env.pool_roots(np.full(trials, slot, int), seeds, strict=False)
            if len(failed) or self.env.pool_stopped(roots).any():
                return prior
            return self._search(roots, actions, turn, prior, review=review)
        finally:
            self.env.pool_clear()

    def _scores(self, out, won, dead, *, review):
        monsters = out["monsters"]
        hp = monsters[:, :, self.monster_hp]
        block = monsters[:, :, self.monster_block]
        # Removing an attacker also removes its future turns and the flanking threat.
        progress = 300 - hp.sum(1) - 0.65 * block.sum(1) + 55 * (1 - (hp > 0).sum(1))
        powers = out["powers"]
        weight = self.weights[(powers[:, :, 0] != 0).astype(int), powers[:, :, 1]]
        effects = (weight * powers[:, :, 2].clip(-4, 8)).sum(1)
        state = out["scalars"]
        if review:
            # No more fights after the Heart. Don't award points for unused potions.
            resources = PULSE_HP * state[:, self.s["hp"]]
        else:
            potions = (out["potions"][:, :, self.potion] > 0).sum(1)
            resources = 6 * state[:, self.s["hp"]] + 23 * potions
        calm = state[:, self.s["stance"]] == self.calm
        score = resources + progress + 0.38 * effects + 15 * calm
        score[won] = 1600 + resources[won]
        score[dead] = DEATH
        return score

    def _search(self, roots, actions, turn, prior, *, review):
        env, s = self.env, self.s
        parents = roots
        trials = len(roots)
        width = PULSE_WIDTH if review else WIDTH
        risk = 0.6 * PULSE_HP if review else 3.6
        rows = np.tile(np.arange(trials), len(actions))
        moves = np.repeat(actions, trials)
        groups = np.arange(len(moves))
        original = moves == prior
        best = np.full(len(moves), -np.inf)
        for _ in range(DEPTH):
            # Bound memory even on large grid selections.
            if len(moves) > 4096:
                return prior
            out = env.alloc_pool_block(len(moves))
            nodes = env.pool_expand(parents[rows], moves, out)
            self.nodes += len(moves)
            env.pool_release(parents)
            if out["error_code"].any() or out["truncated"].any():
                return prior
            state = out["scalars"]
            won = out["events"][:, self.win] > 0
            dead = (out["terminated"] > 0) & ~won
            # Some cards advance the turn without an explicit END_TURN.
            done = won | dead | (state[:, s["turn"]] > turn)
            if not review and (original[groups] & done & ~dead).any():
                return prior
            score = self._scores(out, won, dead, review=review)
            np.maximum.at(best, groups[done], score[done])
            live = np.flatnonzero(~done)
            if not len(live):
                break
            # Projected damage only prunes unfinished lines. Complete lines use actual HP.
            gap = np.maximum(0, state[:, s["incoming_max"]] - state[:, s["block"]])
            merit = (
                score
                + 18 * state[:, s["energy"]]
                + 5 * state[:, s["hand_size"]]
                + 12 * (state[:, s["stance"]] == self.wrath)
                - risk * gap
            )
            keep = live[_frontier(groups[live], merit[live], state[live, s["block"]], width)]
            env.pool_release(np.delete(nodes, keep))
            parents = nodes[keep]
            rows, moves = np.nonzero(out["mask"][keep] & self.allowed)
            if not len(moves):
                break
            groups = groups[keep[rows]]
        # A depth cutoff is not evidence of death. Leave inconclusive turns alone.
        if not np.isfinite(best).all() or (best == DEATH).all():
            return prior
        values = best.reshape(len(actions), trials)
        if review:
            return _review_end(actions, prior, values)
        return int(actions[values.mean(1).argmax()])


class SpearSearch(TurnSearch):
    def __init__(self, game):
        if game.character != "watcher" or len(game.observe()["scalars"]) != 1:
            raise ValueError("Spear search requires a single Watcher run")
        super().__init__(game)

    def protect(self, obs, prior):
        """Keep the policy's move if any sampled follow-up gets it through this turn."""
        state = obs["scalars"]
        turn = int(state[self.s["turn"]])
        if state[self.s["floor"]] not in (55, 56) or turn <= 0:
            return prior
        # Leave room for chip damage such as Beat of Death and Burns.
        if state[self.s["hp"]] + state[self.s["block"]] > state[self.s["incoming_max"]] + 6:
            return prior
        return self._sample(obs, turn, prior, review=False)

    def reconsider(self, obs, prior):
        """Double-check a proposed end of turn in the Heart fight, after rescue search."""
        state = obs["scalars"]
        turn = int(state[self.s["turn"]])
        if state[self.s["floor"]] != 56 or turn <= 0 or VERB[prior] != "END_TURN":
            return prior
        return self._sample(obs, turn, prior, review=True)
