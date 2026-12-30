"""Compare a few first plays on shared public samples of the current fight."""

import numpy as np
from sts_env import layout

from .build import BOSSES
from .silent_forecast import ELITES, HP_TRIGGERS, Decision, combat_options
from .tactics import CARDS, RELICS, SOURCE, VERB

TRIALS = 4


class FightTactics:
    def __init__(self, game, follow, rule):
        self.game = game
        self.follow = follow
        self.rule = rule
        self.s = rule.guard.s
        self.e = {c.name: c.offset for c in game.schema["events"].columns}
        self.kill = [self.s[f"free_kill_plays_{i}"] for i in range(3)]

    def decision(self, obs, prior, scores):
        st, s = obs["scalars"], self.s
        if (
            st[s["decision_kind"]] != self.rule.guard.choices["COMBAT_TURN"]
            or st[s["act"]] not in (1, 2)
            or st[s["runic_dome"]]
            or st[s["obs_overflow"]]
            or st[s["turn"]] <= 0
            or (layout.free_kill_mask(st[self.kill]) & obs["mask"]).any()
        ):
            return None
        floor, turn = int(st[s["floor"]]), int(st[s["turn"]])
        room = self.game.schema.enums["room_symbol"][obs["paths"][0, self.rule.guard.symbol]]
        danger = int(st[s["incoming_max"]]) - int(st[s["block"]])
        opening = not st[s["cards_played_this_turn"]] and (
            room in ELITES or room == "BOSS" or (st[s["act"]] == 2 and danger >= 8)
        )
        ordered = sorted(scores, key=scores.get, reverse=True)
        # Reserve candidate slots even if the student ranks the draw or refund last.
        synergy = []
        for a in ordered:
            if VERB[a] != "PLAY":
                continue
            name = CARDS[obs["cards"][SOURCE[a], 0]]
            if (name == "Underhanded Strike" and st[s["discarded_this_turn"]]) or (
                name == "Acrobatics" and (opening or danger >= st[s["hp"]])
            ):
                synergy.append(a)
        if not opening and not synergy:
            return None
        choices = [
            a
            for a in (*synergy, *ordered)
            if VERB[a] in ("PLAY", "USE_POTION")
            and not self.rule.guard.restrict(obs, a)
            and self.rule.reserve.restrict(obs, a) is None
        ]
        actions = combat_options(obs, prior, choices, idle=False)
        if len(actions) < 2:
            return None
        sensitive = any(RELICS[r] in HP_TRIGGERS for r in obs["relics"][:, 0] if r)
        sensitive |= floor < 16 and BOSSES[st[s["act_boss_id"]]] == "Hexaghost"
        return Decision(floor, turn, actions, sensitive)

    def compare(self, obs, prior, scores):
        env = self.game.env
        if env.pool_live:
            return None
        decision = self.decision(obs, prior, scores)
        if decision is None:
            return None
        try:
            results = self._simulate(
                env, decision, int(obs["scalars"][self.s["cards_played_this_turn"]])
            )
        finally:
            env.pool_clear()
        if results is None:
            return None
        pick = decision.rank(results)
        if not pick:
            return None
        return {
            "prior": int(prior),
            "pick": decision.actions[pick],
            "samples": TRIALS,
            "hp_sensitive": bool(decision.hp_sensitive),
            "actions": list(decision.actions),
            "totals": results.sum(axis=1).tolist(),
        }

    def _simulate(self, env, decision, step):
        # No real game seed, draw pile order, or future rooms. Each first
        # action gets one child of every root. Stop before choosing rewards.
        seeds = decision.seeds(step, TRIALS)
        roots, failed = env.pool_roots([0] * TRIALS, seeds, strict=False)
        if len(failed) or env.pool_stopped(roots).any():
            return None
        moves = np.repeat(decision.actions, TRIALS)
        ids = np.arange(len(moves))
        results = np.zeros((len(ids), 3), dtype=np.int64)
        s, e = self.s, self.e
        for depth in range(64):
            out = env.alloc_pool_block(len(ids))
            if not depth:
                slots = env.pool_expand(np.tile(roots, len(decision.actions)), moves, out)
            else:
                env.pool_step(slots, moves, out)
            state, events = out["scalars"], out["events"]
            won = events[:, e["combat_won"]] > 0
            died = events[:, e["death"]] > 0
            if (
                out["error_code"].any()
                or out["truncated"].any()
                or events[:, [e["illegal"], e["final_overflow"], e["escaped"]]].any()
                or state[:, s["obs_overflow"]].any()
                or (out["terminated"].astype(bool) & ~(won | died)).any()
            ):
                return None
            results[ids, 2] += events[:, e["potions_used"]]
            results[ids[won], 0] = 1
            results[ids[won], 1] = state[won, s["hp"]]
            live = np.flatnonzero(~(won | died))
            if not len(live):
                return results.reshape(-1, TRIALS, 3)
            ids = ids[live]
            slots = slots[live]
            masks = out["mask"][live]
            counts = masks.sum(1)
            if (counts == 0).any():
                return None
            moves = masks.argmax(1)
            many = counts > 1
            if many.any():
                idx = live[many]
                selected = np.asarray(
                    self.follow({k: out[k][idx] for k in self.game.schema.obs_tables})
                )
                if (
                    selected.shape != idx.shape
                    or selected.dtype.kind not in "iu"
                    or (selected < 0).any()
                    or (selected >= masks.shape[1]).any()
                ):
                    return None
                moves[many] = selected
                if not masks[np.arange(len(moves)), moves].all():
                    return None
        # A capped branch is not a loss. Discard the entire comparison.
        return None
