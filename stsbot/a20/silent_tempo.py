"""Compare plays, potions and ending the turn before Time Warp limits the next hand."""

import numpy as np

from .silent_finisher import MONSTER
from .silent_lethal import POWER
from .tactics import VERB

TRIALS = 3
END = int(np.flatnonzero(VERB == "END_TURN")[0])
EATER = MONSTER.index("TimeEater")
CLOCK = POWER.index("Time Warp")
POISON = POWER.index("Poison")
CANDIDATES = np.isin(VERB, ["PLAY", "USE_POTION", "END_TURN"])


def _power(powers, effect):
    enemy = (powers[..., 0] == 1) & (powers[..., 1] == effect)
    return np.where(enemy, powers[..., 2], 0).sum(axis=-1)


def _select(actions, prior, values, survived):
    """Prefer a gain in two of the three paired worlds without losing survival."""
    original = int(np.flatnonzero(actions == prior)[0])
    best = int(values.sum(axis=1).argmax())
    delta = values[best] - values[original]
    if (
        survived[best].sum() >= survived[original].sum()
        and delta.mean() > 4
        and np.count_nonzero(delta > 0) >= 2
    ):
        return int(actions[best])
    return prior


class TimeEaterSearch:
    """Follow the frozen student inside independent public samples of one combat."""

    def __init__(self, game, follow):
        self.game = game
        self.follow = follow
        schema = game.schema
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.win = schema.col("events", "combat_won")
        self.hp = schema.col("monsters", "hp")

    def eligible(self, obs, prior):
        state, s = obs["scalars"], self.s
        free = s["free_kill_plays_0"]
        return (
            state[s["floor"]] == 50
            and state[s["ascension"]] == 0
            and state[s["decision_kind"]] == self.combat
            and not state[s["runic_dome"]]
            and not state[s["obs_overflow"]]
            and not state[free : free + 3].any()
            and VERB[prior] == "PLAY"
            and obs["mask"][END]
            and obs["monsters"][0, 0] == EATER
            and _power(obs["powers"], CLOCK) in (9, 10)
            and _power(obs["powers"], POISON) < obs["monsters"][0, self.hp]
        )

    def _value(self, out, enemy_hp, won, terminal):
        # The value at the first decision two turns ahead is a heuristic.
        state, s = out["scalars"], self.s
        hp = state[:, s["hp"]].astype(float)
        incoming = np.maximum(0, state[:, s["incoming_max"]] - state[:, s["block"]])
        remaining = out["monsters"][:, 0, self.hp]
        poison = _power(out["powers"], POISON)
        clock = _power(out["powers"], CLOCK)
        pressure = 0.4 * np.maximum(incoming - 9, 0) + 1.4 * np.maximum(clock - 7, 0)
        progress = enemy_hp - remaining + np.minimum(poison * 1.6, remaining)
        return np.where(won, 135, np.where(terminal, -85, hp + 0.12 * progress - pressure))

    def _compare(self, obs, prior, slot):
        env = self.game.env
        turn = int(obs["scalars"][self.s["turn"]])
        # Every action starts from the same three draws. Neither the actual game
        # seed nor the order of unseen cards is available to the scorer.
        seeds = 753421 + 16711 * turn + 118081 * np.arange(TRIALS, dtype=np.uint64)
        roots, failed = env.pool_roots(np.full(TRIALS, slot, dtype=np.int64), seeds, strict=False)
        if len(failed) or env.pool_stopped(roots).any():
            return prior
        actions = np.flatnonzero(obs["mask"] & CANDIDATES)
        moves = np.repeat(actions, TRIALS)
        active = np.arange(len(moves))
        values = np.zeros(len(moves))
        survived = np.zeros(len(moves), bool)
        enemy_hp = float(obs["monsters"][0, self.hp])
        for depth in range(46):
            out = env.alloc_pool_block(len(active))
            if depth == 0:
                children = env.pool_expand(np.tile(roots, len(actions)), moves, out)
            else:
                env.pool_step(children, moves, out)
            if out["error_code"].any() or out["truncated"].any():
                return prior
            won = out["events"][:, self.win] > 0
            terminal = out["terminated"].astype(bool)
            stop = terminal | won | (out["scalars"][:, self.s["turn"]] >= turn + 2)
            if stop.any():
                finished = active[stop]
                values[finished] = self._value(out, enemy_hp, won, terminal)[stop]
                survived[finished] = (won | ~terminal)[stop]
            live = np.flatnonzero(~stop)
            if not len(live):
                return _select(
                    actions, prior, values.reshape(-1, TRIALS), survived.reshape(-1, TRIALS)
                )
            active = active[live]
            children = children[live]
            mask = out["mask"][live]
            counts = np.count_nonzero(mask, axis=1)
            if not counts.all():
                return prior
            moves = mask.argmax(axis=1)
            choose = np.flatnonzero(counts > 1)
            if len(choose):
                moves[choose] = self.follow(
                    {k: out[k][live[choose]] for k in self.game.schema.obs_tables}
                )
        # Leave unusually long or unresolved continuations to the existing policy.
        return prior

    def choose(self, obs, prior, *, slot=0):
        if not self.eligible(obs, prior):
            return prior
        # The outer browser policy has returned. Its branches are no longer in use.
        env = self.game.env
        env.pool_clear()
        try:
            return self._compare(obs, prior, slot)
        finally:
            env.pool_clear()
