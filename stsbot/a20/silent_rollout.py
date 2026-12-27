"""Compare boss moves in parallel on common public-information rollouts."""

import numpy as np
import torch
from sts_env import vocab_names

from .combat_value import TurnFeatures, TurnValue

TIME_EATER = vocab_names()["encounter"].index("Time Eater") + 1


def time_eater(schema, obs):
    return obs["scalars"][:, schema.col("scalars", "act_boss_id")] == TIME_EATER


class SilentRollout:
    """Use a separate set of simulated worlds for each real decision."""

    def __init__(self, sim, floor, model, trials=2, turns=2):
        if floor not in (33, 50) or trials < 1 or turns < 1:
            raise ValueError("Expected a positive search budget for floor 33 or 50")
        self.sim = sim
        self.floor = floor
        self.trials = trials
        self.turns = turns
        schema = sim.game.schema
        self.features = TurnFeatures(schema)
        self.s = self.features.s
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.events = [
            schema.col("events", k)
            for k in ("hp_healed", "hp_lost", "dmg_dealt", "combat_won", "potions_used")
        ]
        self.value = TurnValue.load(model).to(sim.device)

    def utility(self, win, hp, progress):
        if self.floor == 33:
            return 1.8 * win + 0.35 * hp + 0.42 * progress
        return win + 0.8 * hp + 1.2 * progress

    @torch.inference_mode()
    def choose(self, active, prior):
        game = self.sim.game
        obs = game.observe()
        s = self.s
        st = obs["scalars"]
        select = (
            active
            & (st[:, s["floor"]] == self.floor)
            & (st[:, s["decision_kind"]] == self.combat)
            & (obs["mask"].sum(1) > 1)
        )
        slots = np.flatnonzero(select)
        if not len(slots):
            return prior
        try:
            return self._search(game.env, slots, prior, obs)
        finally:
            game.env.pool_clear()

    def _search(self, env, slots, prior, obs):
        trials = self.trials
        turn = self.s["turn"]
        turns = obs["scalars"][slots, turn].astype(np.int64)
        # The root seeds depend on public turn number and trial only. All moves
        # at a decision get identical samples of hidden information.
        seeds = 9707533 + 7919 * turns[:, None] + 104729 * np.arange(trials)
        roots, failed = env.pool_roots(np.repeat(slots, trials), seeds.ravel(), strict=False)
        ok = ~env.pool_stopped(roots)
        ok[failed] = False
        valid = ok.reshape(-1, trials).all(1)
        if not valid.any():
            return prior
        slots = slots[valid]
        owners, actions = np.nonzero(obs["mask"][slots])
        ids = np.arange(len(actions) * trials)
        parents = roots.reshape(-1, trials)[valid][owners].ravel()
        moves = np.repeat(actions, trials)
        until = np.repeat(turns[valid][owners] + self.turns, trials)
        health = np.repeat(obs["scalars"][slots[owners], self.s["hp"]], trials).astype(np.float32)
        scores = np.zeros(len(ids), np.float32)
        for depth in range(80):
            out = env.alloc_pool_block(len(ids))
            if depth == 0:
                children = env.pool_expand(parents, moves, out)
            else:
                env.pool_step(children, moves, out)
            if out["error_code"].any() or out["truncated"].any():
                raise RuntimeError("Invalid simulation")
            heal, loss, dmg, clear, used = out["events"][:, self.events].T
            health += heal - loss
            scores[ids] += (heal - loss) * 0.003 + dmg * 0.00032 - 0.025 * used
            won = clear > 0
            done = won | (out["terminated"] > 0)
            if won.any():
                hp = health[won].clip(0, 80) / 80
                scores[ids[won]] += self.utility(1, hp, 1 if self.floor == 33 else hp)
            cut = (out["scalars"][:, turn] >= until[ids]) | (depth == 79)
            stop = np.flatnonzero(cut & ~done)
            if len(stop):
                x = torch.from_numpy(self.features(out, stop)).to(self.sim.device)
                p, h, last = self.value(x).sigmoid().cpu().numpy().T
                scores[ids[stop]] += self.utility(p, h, last)
            keep = ~(done | cut)
            if not keep.any():
                break
            ids = ids[keep]
            health = health[keep]
            children = children[keep]
            remaining = np.flatnonzero(keep)
            masks = out["mask"][remaining]
            moves = masks.argmax(1)
            multiple = masks.sum(1) > 1
            if multiple.any():
                idx = remaining[multiple]
                moves[multiple] = self.sim.infer(
                    {k: out[k][idx] for k in self.sim.game.schema.obs_tables}
                )
        expected = scores.reshape(-1, trials).mean(1) + 0.018 * (actions == prior[slots[owners]])
        starts = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
        high = np.maximum.reduceat(expected, starts)
        best = np.minimum.reduceat(
            np.where(expected >= high[owners] - 1e-6, actions, obs["mask"].shape[1]), starts
        )
        result = prior.copy()
        result[slots] = best
        return result
