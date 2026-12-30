"""Batched lookahead for Defect boss and elite encounters."""

import numpy as np
import torch

from .combat_value import TurnFeatures, TurnValue
from .defect_boss import BOSSES, MODELS
from .defect_fight import FightCost, FightState


class BossRollout:
    """Compare legal moves on the same resampled worlds per encounter.

    Adapt the City and double-boss scoring in scripts/browser/search.py to the
    native pool. The student plays each continuation without invoking search again.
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
        self.fight = None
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

    @torch.no_grad()
    def endgame(self, obs, active, chosen):
        """Estimate the next turn in the Beyond, or simulate a full attack cycle in Act 4."""
        state = obs["scalars"]
        eligible = active & (obs["mask"].sum(1) > 1)
        floor = state[:, self.s["floor"]]
        for name, scope in (
            ("elite", state[:, self.s["act"]] == 3),
            ("spire", floor == 55),
            ("heart", floor == 56),
        ):
            slots = np.flatnonzero(eligible & scope)
            if len(slots):
                if name == "elite" and name not in self.models:
                    self.models[name] = TurnValue.load(MODELS / "planner" / "elite.npz")
                self._compare(obs, slots, chosen, name)

    @torch.no_grad()
    def encounters(self, obs, active, chosen):
        """Estimate the cost of the rest of the fight after playing out this turn."""
        slots = np.flatnonzero(active & (obs["mask"].sum(1) > 1))
        if not len(slots):
            return
        if self.fight is None:
            self.fight = (
                FightState(self.games.schema),
                FightCost.load(MODELS / "planner" / "fight.npz"),
            )
        self._compare(obs, slots, chosen, "fight")

    def _compare(self, obs, slots, chosen, name):
        env = self.games.env
        state = obs["scalars"]
        turns = state[slots, self.s["turn"]]
        trials = 4 if name in ("spire", "heart") else self.trials
        # Same synthetic draw order for siblings. Never use the run seed or slot ID.
        seeds = 9707533 + 7919 * turns[:, None] + 104729 * np.arange(trials)
        try:
            roots, failed = env.pool_roots(
                np.repeat(slots, trials), seeds.ravel().astype(np.uint64), strict=False
            )
            valid = ~env.pool_stopped(roots)
            valid[failed] = False
            keep = valid.reshape(-1, trials).all(1)
            if not keep.any():
                return
            slots = slots[keep]
            owners, options = np.nonzero(obs["mask"][slots])
            parents = roots.reshape(-1, trials)[keep][owners].ravel()
            rows = np.repeat(slots[owners], trials)
            scores = self._values(parents, np.repeat(options, trials), state[rows], name)
        finally:
            env.pool_clear()
        mean = scores.reshape(-1, trials).mean(1)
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
        if name == "heart":
            return 5 * win
        if name == "elite":
            return 1.6 * win + 0.9 * hp + 0.4 * progress
        if name == "spire":
            return 2 * win + 0.8 * hp + progress
        if name == "summit":
            # A0 ends after one fight. The healthy-win head is only a training target.
            return 2 * win + 0.4 * hp
        if name == "city":
            # The third output estimates the fraction of boss HP depleted.
            return 1.8 * win + 0.35 * hp + 0.42 * progress
        # In the Beyond the third output predicts surviving both fights.
        return win + 0.8 * hp + 1.2 * progress

    def _rollout(self, roots, moves, state, turns, limit):
        """Advance each branch until it wins, loses or reaches the planning horizon."""
        env, s = self.games.env, self.s
        ids = np.arange(len(roots))
        for depth in range(limit):
            out = env.alloc_pool_block(len(ids))
            if depth == 0:
                children = env.pool_expand(roots, moves, out)
                env.pool_release(np.unique(roots))
            else:
                env.pool_step(children[ids], moves, out)
            if out["error_code"].any():
                raise RuntimeError("Invalid combat rollout")
            done = (
                (out["events"][:, self.events[3]] > 0)
                | (out["terminated"] > 0)
                | (out["truncated"] > 0)
            )
            stop = (out["scalars"][:, s["turn"]] >= state[ids, s["turn"]] + turns) | (
                depth == limit - 1
            )
            cut = np.flatnonzero(stop & ~done)
            yield depth, ids, out, done, cut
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

    def _fight_values(self, roots, moves, state):
        features, model = self.fight
        scores = np.zeros(len(roots))
        for _, ids, out, done, cut in self._rollout(roots, moves, state, 1, 32):
            heal, loss, damage, won, used = out["events"][:, self.events].T
            scores[ids] += heal - loss + 0.025 * damage - 5 * used
            scores[ids[done & (won == 0)]] -= 45
            scores[ids[won > 0]] += 1
            if len(cut):
                scores[ids[cut]] -= model.cost(features(out, cut))
        # The shared tie-break in _compare gives the student a 0.9 HP margin.
        return scores / 50

    def _values(self, roots, moves, state, name):
        s = self.s
        if name == "fight":
            return self._fight_values(roots, moves, state)
        scores = np.zeros(len(roots))
        hp = state[:, s["hp"]].copy()
        final_act = name in ("spire", "heart")
        turns = 3 if final_act else 1
        limit = {"spire": 64, "heart": 96}.get(name, 32)
        damage_weight, potion_cost = (0.003, 0.002) if name == "heart" else (0.00032, 0.025)
        current = state[:, s["turn"]].copy()
        for depth, ids, out, done, cut in self._rollout(roots, moves, state, turns, limit):
            heal, loss, damage, won, used = out["events"][:, self.events].T
            hp[ids] += heal - loss
            scores[ids] += (heal - loss) * 0.003 + damage * damage_weight - used * potion_cost
            win = won > 0
            if final_act:
                # If all long lines lose, prefer surviving the next hit over chip damage.
                following = out["scalars"][:, s["turn"]]
                advanced = (following > current[ids]) & ~done
                scores[ids[advanced]] += 0.25 + 0.002 * hp[ids[advanced]]
                current[ids] = following
                if depth == 0:
                    scores[ids[done & ~win]] -= 10
            if win.any():
                survivors = ids[win]
                health = hp[survivors].clip(0, 80) / 80
                # Only the first of the two A20 bosses must carry HP into another fight.
                another = (state[survivors, s["floor"]] == 50) & (
                    state[survivors, s["ascension"]] == 20
                )
                progress = np.where(another, health, 1)
                scores[survivors] += self.utility(name, 1, health, progress)
            if len(cut) and final_act:
                enemy = out["monsters"][cut, :, self.features.m["hp"]]
                health = hp[ids[cut]].clip(0, 80) / 80
                if name == "heart":
                    # The Heart scales. Reward damage before the next attack cycle.
                    progress = 1 - enemy.sum(1).clip(0, 800) / 800
                    scores[ids[cut]] += 0.6 + health + 2 * progress
                else:
                    # Preserve HP and reward ending Surrounded.
                    progress = 1 - enemy.sum(1).clip(0, 320) / 320
                    single = (enemy > 0).sum(1) == 1
                    scores[ids[cut]] += 0.6 + 0.9 * health + progress + 0.35 * single
            elif len(cut):
                x = torch.from_numpy(self.features(out, cut))
                predictions = self.models[name](x).sigmoid().numpy().T
                scores[ids[cut]] += self.utility(name, *predictions)
        return scores
