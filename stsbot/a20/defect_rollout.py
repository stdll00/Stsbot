"""Batched one-turn lookahead using encounter-specific Defect boss evaluators."""

import numpy as np
import torch

from .combat_value import TurnFeatures, TurnValue
from .defect_boss import BOSSES, MODELS


class BossRollout:
    """Compare legal moves on the same two resampled worlds per encounter.

    Adapt the City and double-boss scoring in scripts/browser/search.py to the
    native pool. The student finishes the turn without invoking search again.
    """

    trials = 2
    time_eater = BOSSES.index("Time Eater")

    def __init__(self, games, student):
        self.games = games
        self.student = student
        self.encode = student.encoder(games.schema)
        self.features = TurnFeatures(games.schema)
        self.s = self.features.s
        self.models = {}
        self.summit = True
        self.events = [
            games.schema.col("events", k)
            for k in ("hp_healed", "hp_lost", "dmg_dealt", "combat_won", "potions_used")
        ]

    @torch.no_grad()
    def apply(self, obs, bosses, chosen):
        state, s = obs["scalars"], self.s
        level = state[:, s["ascension"]]
        eligible = bosses & (obs["mask"].sum(1) > 1)
        if not eligible.any():
            return
        floor = state[:, s["floor"]]
        single = (level == 0) & (floor == 50)
        double = (level == 20) & np.isin(floor, (50, 51))
        if not self.summit:
            # The previous version only used the A20 model against Time Eater at A0.
            double |= single & (state[:, s["act_boss_id"]] == self.time_eater)
        for name, scope in (
            ("city", (level == 20) & (floor == 33)),
            ("double", double),
            ("summit", self.summit & single),
        ):
            slots = np.flatnonzero(eligible & scope)
            if len(slots):
                if name not in self.models:
                    self.models[name] = TurnValue.load(MODELS / "planner" / (name + ".npz"))
                self._compare(obs, slots, chosen, name)

    def _compare(self, obs, slots, chosen, name):
        env = self.games.env
        state = obs["scalars"]
        turns = state[slots, self.s["turn"]]
        # Same synthetic draw order for siblings. Never use the run seed or slot ID.
        seeds = 9707533 + 7919 * turns[:, None] + 104729 * np.arange(self.trials)
        try:
            roots, failed = env.pool_roots(
                np.repeat(slots, self.trials), seeds.ravel().astype(np.uint64), strict=False
            )
            valid = ~env.pool_stopped(roots)
            valid[failed] = False
            keep = valid.reshape(-1, self.trials).all(1)
            if not keep.any():
                return
            slots = slots[keep]
            owners, options = np.nonzero(obs["mask"][slots])
            parents = roots.reshape(-1, self.trials)[keep][owners].ravel()
            rows = np.repeat(slots[owners], self.trials)
            scores = self._values(parents, np.repeat(options, self.trials), state[rows], name)
        finally:
            env.pool_clear()
        mean = scores.reshape(-1, self.trials).mean(1)
        # Keep the prior when sibling estimates differ only slightly.
        mean += 0.018 * (options == chosen[slots[owners]])
        for i, slot in enumerate(slots):
            candidates = np.flatnonzero(owners == i)
            scores = mean[candidates]
            high = scores.max()
            if np.isfinite(high):
                # Identical copies can differ in the last float32 digits with batch size.
                best = candidates[np.argmax(scores >= high - 1e-6)]
                chosen[slot] = options[best]

    @staticmethod
    def utility(name, win, hp, progress):
        if name == "summit":
            # A0 ends after one fight. The healthy-win head is only a training target.
            return 2 * win + 0.4 * hp
        if name == "city":
            # The third output estimates the fraction of boss HP depleted.
            return 1.8 * win + 0.35 * hp + 0.42 * progress
        # In the Beyond the third output predicts surviving both fights.
        return win + 0.8 * hp + 1.2 * progress

    def _values(self, roots, moves, state, name):
        env, s = self.games.env, self.s
        scores = np.zeros(len(roots))
        hp = state[:, s["hp"]].copy()
        ids = np.arange(len(roots))
        for depth in range(32):
            out = env.alloc_pool_block(len(ids))
            if depth == 0:
                children = env.pool_expand(roots, moves, out)
                env.pool_release(np.unique(roots))
            else:
                env.pool_step(children[ids], moves, out)
            if out["error_code"].any():
                raise RuntimeError("Invalid boss rollout")
            heal, loss, damage, won, used = out["events"][:, self.events].T
            hp[ids] += heal - loss
            scores[ids] += (heal - loss) * 0.003 + damage * 0.00032 - used * 0.025
            win = won > 0
            done = win | (out["terminated"] > 0) | (out["truncated"] > 0)
            if win.any():
                survivors = ids[win]
                health = hp[survivors].clip(0, 80) / 80
                # Only the first of the two A20 bosses must carry HP into another fight.
                another = (state[survivors, s["floor"]] == 50) & (
                    state[survivors, s["ascension"]] == 20
                )
                progress = np.where(another, health, 1)
                scores[survivors] += self.utility(name, 1, health, progress)
            stop = (out["scalars"][:, s["turn"]] > state[ids, s["turn"]]) | (depth == 31)
            cut = np.flatnonzero(stop & ~done)
            if len(cut):
                x = torch.from_numpy(self.features(out, cut))
                predictions = self.models[name](x).sigmoid().numpy().T
                scores[ids[cut]] += self.utility(name, *predictions)
            live = np.flatnonzero(~done & ~stop)
            if not len(live):
                break
            ids = ids[live]
            legal = out["mask"][live]
            moves = legal.argmax(1)
            choose = legal.sum(1) > 1
            if choose.any():
                x = self.encode({k: v[live[choose]] for k, v in out.items()})
                moves[choose] = x.engine_actions(self.student(x)[0].argmax(1))
        return scores
