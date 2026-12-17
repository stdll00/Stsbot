"""A short beam search teacher over resampled copies of public combat states."""

import numpy as np
from sts_env import vocab_names

from .tactics import VERB


class TurnSearch:
    def __init__(self, games, width=4, depth=7):
        self.games = games
        self.width = width
        self.depth = depth
        schema = games.schema
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.e = {c.name: c.offset for c in schema["events"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.normal = schema.code("room_symbol", "MONSTER")
        self.wrath = schema.code("stance", "WRATH")
        self.calm = schema.code("stance", "CALM")
        self.frost = vocab_names()["orb"].index("Frost") + 1
        self.lightning = vocab_names()["orb"].index("Lightning") + 1
        self.powers = {v: i + 1 for i, v in enumerate(vocab_names()["power"])}
        self.allowed = ~np.isin(VERB, ["DISCARD_POTION", "RESERVED"])

    def _potential(self, out):
        """Value persistent effects and enemy status beyond the current turn."""
        powers = out["powers"]
        player = powers[:, :, 0] == 0

        def amount(name, own=True):
            mask = (player == own) & (powers[:, :, 1] == self.powers[name])
            return (mask * powers[:, :, 2]).sum(1)

        value = 3 * amount("Strength") + 4 * amount("Dexterity")
        value += 2 * amount("Weakened", False) + 2 * amount("Vulnerable", False)
        if self.games.character == "defect":
            orbs = out["orbs"]
            passive = orbs[:, :, 1]
            value += 5 * amount("Focus")
            value += ((orbs[:, :, 0] == self.frost) * passive * 2).sum(1)
            value += ((orbs[:, :, 0] == self.lightning) * passive).sum(1)
        elif self.games.character == "silent":
            value += 2 * amount("Poison", False)
        elif self.games.character == "watcher":
            stance = out["scalars"][:, self.s["stance"]]
            value += 5 * (stance == self.calm) - 3 * (stance == self.wrath)
        return value

    def plan(self, active):
        """Return an engine action or -1 per slot. Never expand a live hidden world."""
        obs = self.games.observe()
        state = obs["scalars"]
        eligible = active & (state[:, self.s["decision_kind"]] == self.combat)
        slots = np.flatnonzero(eligible & (obs["mask"].sum(1) > 1))
        best = np.full(len(active), -1, dtype=int)
        if not len(slots):
            return best
        env = self.games.env
        try:
            # Use the same sampled future for all siblings, independent of slot,
            # evaluation seed, genuine RNG state and the actual draw order.
            seeds = (state[slots, self.s["turn"]].astype(np.uint64) + 1) * 7919
            roots, failed = env.pool_roots(slots, seeds, strict=False)
            valid = ~env.pool_stopped(roots)
            valid[failed] = False
            owners = slots[valid]
            self._expand(roots[valid], owners, obs["mask"][owners], state, best)
        finally:
            env.pool_clear()
        return best

    def _expand(self, parents, owners, masks, state, best):
        env = self.games.env
        s, e = self.s, self.e
        opening = np.full(len(parents), -1, dtype=int)
        total = np.zeros(len(parents))
        spent = np.zeros(len(parents))
        high = np.full(len(state), -np.inf)
        potion_cost = np.where(state[:, s["room_kind"]] == self.normal, 19, 6)
        # A pure block loop runs into the engine's turn cap. Put more weight
        # on making progress once the fight has run for several turns.
        hp_cost = np.where(state[:, s["turn"]] < 6, 1.8, 1.15)
        for depth in range(self.depth):
            row, actions = np.nonzero(masks & self.allowed)
            if not len(row):
                break
            out = env.alloc_pool_block(len(row))
            children = env.pool_expand(parents[row], actions, out)
            env.pool_release(parents)
            owners = owners[row]
            opening = opening[row] if depth else actions
            scalars, events = out["scalars"], out["events"]
            won = events[:, e["combat_won"]] > 0
            ended = (events[:, e["turns_ended"]] > 0) | won | (out["terminated"] > 0)
            valid = (out["error_code"] == 0) & (out["truncated"] == 0)
            total = (
                total[row]
                + events[:, e["dmg_dealt"]]
                + 10 * events[:, e["kills"]]
                - hp_cost[owners] * events[:, e["hp_lost"]]
                + 2 * events[:, e["hp_healed"]]
                - potion_cost[owners] * events[:, e["potions_used"]]
            )
            spent = spent[row] + 10 * events[:, e["potions_used"]] + events[:, e["hp_lost"]]
            score = total + self._potential(out)
            # Lethal lines dominate chip damage. Prefer conserving HP and potions on a win.
            score[won] = 1000 - spent[won]
            score[(out["terminated"] > 0) & ~won] -= 10000
            finished = np.flatnonzero(ended & valid)
            if len(finished):
                improved = finished[score[finished] > high[owners[finished]]]
                order = improved[np.argsort(-score[improved], kind="stable")]
                who, first = np.unique(owners[order], return_index=True)
                high[who] = score[order[first]]
                best[who] = opening[order[first]]
            if depth + 1 == self.depth:
                break
            ongoing = np.flatnonzero(~ended & valid)
            if not len(ongoing):
                break
            # Rank partial lines by remaining energy and projected damage to the player.
            risk = np.maximum(scalars[:, s["incoming_max"]] - scalars[:, s["block"]], 0)
            merit = score - hp_cost[owners] * risk + 4 * scalars[:, s["energy"]]
            order = ongoing[np.lexsort((-merit[ongoing], owners[ongoing]))]
            _, counts = np.unique(owners[order], return_counts=True)
            rank = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
            keep = order[rank < self.width]
            env.pool_release(np.delete(children, keep))
            parents, owners, masks = children[keep], owners[keep], out["mask"][keep]
            total, opening, spent = total[keep], opening[keep], spent[keep]
