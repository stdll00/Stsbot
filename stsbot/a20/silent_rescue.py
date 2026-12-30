"""Reconsider a move when a public simulation predicts death this turn."""

import numpy as np

from .silent import SilentSearch


class SilentRescue(SilentSearch):
    """A one-game fallback for the local Silent evaluator.

    Run after the original policy has returned. No branch from this
    forecast or the preceding browser search is used by the beam search.
    """

    def __init__(self, game, follow, *, ascension=0):
        super().__init__(game)
        self.ascension = ascension
        self.follow = follow
        self.width = 5
        self.depth = 8
        self.ascent = self.adaptive = True
        self.hp_cost_scale = 1.8

    def eligible(self, obs):
        st, s = obs["scalars"], self.s
        return (
            st[s["decision_kind"]] == self.combat
            and st[s["ascension"]] == self.ascension
            and not st[s["runic_dome"]]
            and not st[s["obs_overflow"]]
            and int(st[s["incoming_max"]]) - int(st[s["block"]]) >= int(st[s["hp"]])
            and np.count_nonzero(obs["mask"]) > 1
        )

    def _fatal(self, move, turn):
        env = self.games.env
        # Independent of the actual seed and of the beam search's sample.
        roots, failed = env.pool_roots(
            np.array([0]), np.array([621973 + turn * 104729], dtype=np.uint64), strict=False
        )
        if len(failed) or env.pool_stopped(roots)[0]:
            return False
        out = env.alloc_pool_block(1)
        for depth in range(28):
            actions = np.array([move], dtype=np.int64)
            if depth == 0:
                branches = env.pool_expand(roots, actions, out)
            else:
                env.pool_step(branches, actions, out)
            if out["error_code"][0] or out["truncated"][0]:
                return False
            events = out["events"][0]
            if events[self.e["death"]]:
                return True
            if (
                out["terminated"][0]
                or events[self.e["combat_won"]]
                # With Well-Laid Plans the enemy has yet to attack during retain.
                or (not self.through_retain and events[self.e["turns_ended"]])
                or out["scalars"][0, self.s["turn"]] > turn
            ):
                return False
            mask = out["mask"][0]
            if not mask.any():
                return False
            if np.count_nonzero(mask) == 1:
                move = int(mask.argmax())
            else:
                view = {k: out[k][0] for k in self.games.schema.obs_tables}
                move = self.follow(view)
        # A very long turn or an unsupported sample is not evidence of death.
        return False

    def choose(self, obs, prior):
        if not self.eligible(obs) or self.games.env.pool_live:
            return prior
        env = self.games.env
        env.pool_clear()
        try:
            if not self._fatal(prior, int(obs["scalars"][self.s["turn"]])):
                return prior
        finally:
            env.pool_clear()
        best = int(self.plan(np.array([True]))[0])
        return best if best >= 0 and obs["mask"][best] else prior
