"""A short beam search teacher over resampled copies of public combat states."""

import numpy as np
from sts_env import vocab_names

from .tactics import MARK_OF_THE_BLOOM, SOURCE, VERB

POTIONS = ("", *vocab_names()["potion"])
SETUP = frozenset({"Ancient Potion", "BlessingOfTheForge", "PowerPotion"})
SUSTAINED = frozenset({"Strength Potion", "EssenceOfSteel", "LiquidBronze", "CultistPotion"})


class TurnSearch:
    def __init__(self, games, width=4, depth=7):
        self.ascent = False
        self.adaptive = False
        self.forecast = None
        self.hp_cost_scale = 1.0
        self.through_retain = False
        self.games = games
        self.width = width
        self.depth = depth
        schema = games.schema
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.e = {c.name: c.offset for c in schema["events"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.normal = schema.code("room_symbol", "MONSTER")
        self.elite = schema.code("room_symbol", "ELITE")
        self.boss = schema.code("room_symbol", "BOSS")
        self.wrath = schema.code("stance", "WRATH")
        self.calm = schema.code("stance", "CALM")
        self.frost = vocab_names()["orb"].index("Frost") + 1
        self.lightning = vocab_names()["orb"].index("Lightning") + 1
        self.powers = {v: i + 1 for i, v in enumerate(vocab_names()["power"])}
        self.block_col = schema.col("monsters", "block")
        self.minion_col = schema.col("monsters", "minion")
        self.hp_col = schema.col("monsters", "hp")
        self.potion_col = schema.col("potions", "potion_id")
        self.allowed = ~np.isin(VERB, ["DISCARD_POTION", "RESERVED"])

    def opening_potions(self, obs, slots, actions):
        """Spend long-lived buffs early in dangerous Act 2 fights."""
        s = self.s
        state = obs["scalars"]
        rooms = state[:, s["room_kind"]]
        danger = (rooms == self.elite) | (rooms == self.boss) | (state[:, s["hp"]] <= 30)
        eligible = (
            slots
            & danger
            & (state[:, s["act"]] == 2)
            & (state[:, s["turn"]] == 1)
            & (state[:, s["decision_kind"]] == self.combat)
        )
        for i in np.flatnonzero(eligible):
            for a in np.flatnonzero(obs["mask"][i]):
                if VERB[a] != "USE_POTION":
                    continue
                name = POTIONS[obs["potions"][i, SOURCE[a], self.potion_col]]
                if name in SETUP or (self.games.character != "silent" and name in SUSTAINED):
                    actions[i] = a
                    break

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

    def _forecast_cost(self, out, owners, ended):
        return 0

    def _retained_block(self, obs):
        """Remaining enemy block that will not expire at the turn boundary."""
        powers = obs["powers"]
        rows, slots = np.nonzero(
            (powers[:, :, 1] == self.powers["Barricade"]) & (powers[:, :, 0] > 0)
        )
        if not len(rows):
            return np.zeros(len(powers))
        # Power owners index the current monster rows from 1, even after a kill.
        monsters = powers[rows, slots, 0] - 1
        block = obs["monsters"][rows, monsters, self.block_col]
        return np.bincount(rows, weights=block, minlength=len(powers))

    def _boss_pressure(self, out):
        """Price surviving summons or obstacles to poison in the City."""
        state = out["scalars"]
        boss = (state[:, self.s["act"]] == 2) & (state[:, self.s["room_kind"]] == self.boss)
        if not boss.any():
            return 0
        if self.games.character == "silent":
            powers = out["powers"]
            artifact = (powers[:, :, 0] > 0) & (powers[:, :, 1] == self.powers["Artifact"])
            return 10 * boss * (artifact * powers[:, :, 2]).sum(1)
        monsters = out["monsters"]
        summons = monsters[:, :, self.minion_col] > 0
        return boss * (summons * (monsters[:, :, self.hp_col] + 10)).sum(1)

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
            self._expand(roots[valid], owners, obs, best)
        finally:
            env.pool_clear()
        return best

    def _expand(self, parents, owners, obs, best):
        state, masks = obs["scalars"], obs["mask"][owners]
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
        hp_cost *= self.hp_cost_scale
        no_healing = None
        if self.adaptive and self.ascent:
            relics = obs["relics"]
            marked = (relics[:, :, 0] == MARK_OF_THE_BLOOM).any(1)
            if marked.any():
                no_healing = marked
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
            ended = won | (out["terminated"] > 0)
            if not self.through_retain:
                ended |= events[:, e["turns_ended"]] > 0
            if self.adaptive:
                # Conclude can advance the turn without emitting turns_ended.
                ended |= scalars[:, s["turn"]] > state[owners, s["turn"]]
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
            score = total + self._potential(out) - self._forecast_cost(out, owners, ended)
            if self.adaptive:
                # dmg_dealt counts HP loss only. Charge remaining Barricade
                # once per candidate, not cumulatively for each card played.
                score -= self._retained_block(out)
                if self.ascent:
                    score -= self._boss_pressure(out)
                if no_healing is not None:
                    # Only HP actually lost since the root is permanent. A
                    # later play in the same turn can still block an attack.
                    loss = state[owners, s["hp"]] - scalars[:, s["hp"]]
                    score -= 7 * loss * no_healing[owners]
            # Lethal lines dominate chip damage. Prefer conserving HP and potions on a win.
            score[won] = 1000 - spent[won]
            score[(out["terminated"] > 0) & ~won] -= 10000
            if self.forecast is not None:
                # Only compare completed turns on resampled branches. Keep wins, deaths
                # and partial beam pruning on the original scale.
                rows = np.flatnonzero(
                    ended
                    & valid
                    & ~won
                    & (out["terminated"] == 0)
                    & (scalars[:, s["decision_kind"]] == self.combat)
                )
                if len(rows):
                    future = self.forecast.cost(self.features(out, rows))
                    loss = state[owners[rows], s["hp"]] - scalars[rows, s["hp"]]
                    # spent includes 10 per potion and realized HP loss.
                    cost = spent[rows] + 2 * future + loss
                    score[rows] -= self.forecast.scale * (score[rows] + cost)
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


class PatternSearch(TurnSearch):
    """Price the next attack only for enemies with a publicly determined move."""

    def __init__(self, games, width=8, depth=10):
        super().__init__(games, width, depth)
        schema = games.schema
        self.now = schema.code("intent_when", "NOW")
        self.upcoming = schema.code("intent_when", "NEXT")
        self.fields = {c.name: c.offset for c in schema["intents"].columns}
        self.n_enemies = games.observe()["monsters"].shape[1]

    def attacks(self, obs):
        f = self.fields
        intents = obs["intents"]
        return (
            (intents[:, :, f["when"]] == self.upcoming)
            & (intents[:, :, f["p"]] == 10000)
            & (intents[:, :, f["dmg"]] > 0)
            & (intents[:, :, f["hits"]] > 0)
            & (obs["scalars"][:, None, self.s["runic_dome"]] == 0)
        )

    def plan(self, active):
        obs = self.games.observe()
        slots, rows = np.nonzero(self.attacks(obs))
        if not len(slots):
            self.known = None
        else:
            moves = obs["intents"][slots, rows]
            self.known = np.zeros((len(active), self.n_enemies), dtype=int)
            self.known[slots, moves[:, self.fields["monster"]]] = moves[:, self.fields["move_id"]]
        return super().plan(active)

    def _forecast_cost(self, out, owners, ended):
        if self.known is None:
            return 0
        # Only match the move ID and enemy announced before this expansion.
        # A simulated RNG choice cannot turn a probability into advance knowledge.
        f = self.fields
        intents = out["intents"]
        when = np.where(ended, self.now, self.upcoming)
        rows, cols = np.nonzero(
            (intents[:, :, f["when"]] == when[:, None])
            & (intents[:, :, f["p"]] == 10000)
            & (intents[:, :, f["dmg"]] > 0)
        )
        moves = intents[rows, cols]
        known = self.known[owners[rows], moves[:, f["monster"]]]
        dmg = moves[:, f["dmg"]].astype(float) * moves[:, f["hits"]]
        damage = np.bincount(
            rows, weights=dmg * (moves[:, f["move_id"]] == known), minlength=len(owners)
        )
        block = np.where(ended, out["scalars"][:, self.s["block"]], 0)
        return 1.6 * np.maximum(0, damage - block)
