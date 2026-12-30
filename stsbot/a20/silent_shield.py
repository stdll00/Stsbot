"""Silent A20H public planning against Spire Shield and Spire Spear."""

import numpy as np

from .heart_beam import V
from .silent_heart import SilentBeam

SHIELD = V["monster"].index("SpireShield")
SPEAR = V["monster"].index("SpireSpear")


class SilentShield(SilentBeam):
    """Compare complete turns, including the enemy phase and the next draw."""

    def __init__(self, game):
        super().__init__(game)
        self.turns = 3
        self.hp = game.schema.col("monsters", "hp")
        self.potion = game.schema.col("potions", "potion_id")
        player = {
            "After Image": 55,
            "Noxious Fumes": 22,
            "Thorns": 16,
            "Dexterity": 24,
            "IntangiblePlayer": 135,
            "Accuracy": 10,
            "Envenom": 24,
            "Next Turn Block": 8,
            "Retain Cards": 32,
        }
        enemy = {"Poison": 3, "Strength": -12, "Weakened": 19, "Artifact": -7}
        for owner, table in enumerate((player, enemy)):
            for name, weight in table.items():
                self.weights[owner, V["power"].index(name)] = weight

    def _values(self, out):
        state, s = out["scalars"], self.s
        hp = state[:, s["hp"]]
        incoming = np.maximum(0, state[:, s["incoming_max"]] - state[:, s["block"]])
        # incoming_max is recomputed by the engine, including facing changes.
        enemies = np.maximum(0, out["monsters"][:, :, self.hp])
        alive = (enemies > 0).sum(1)
        powers = out["powers"]
        weights = self.weights[np.minimum(powers[:, :, 0], 1), powers[:, :, 1]]
        setup = (weights * powers[:, :, 2]).sum(1)
        potions = self.potions[out["potions"][:, :, self.potion]].sum(1)
        resources = 16 * hp + 4 * potions
        self._won = out["events"][:, self.clear] > 0
        self._exit_value = 230 + resources
        value = resources + setup - 1.6 * enemies.sum(1) - 90 * alive
        partial = value - 10 * incoming + 22 * state[:, s["energy"]] + 8 * state[:, s["hand_size"]]
        return value, partial, incoming

    def _record(self, best, samples, first, scores, finished, dead):
        # A fast kill is not worth sacrificing HP or a potion needed for the Heart.
        scores[self._won] = self._exit_value[self._won]
        super()._record(best, samples, first, scores, finished, dead)

    def plan(self, obs, prior):
        state, s = obs["scalars"], self.s
        if (
            state[s["floor"]] != 55
            or state[s["ascension"]] != 20
            or not state[s["final_act"]]
            or state[s["obs_overflow"]]
            or not 0 <= prior < len(obs["mask"])
            or not obs["mask"][prior]
            or self.game.env.pool_live
        ):
            return None
        ids = obs["monsters"][:, self.monster]
        if SHIELD not in ids and SPEAR not in ids:
            return None
        mask = obs["mask"]
        legal = np.flatnonzero(mask & self.allowed)
        if len(legal) < 2:
            return None
        self._begin()
        turn = int(state[s["turn"]])
        before = self.nodes
        try:
            pick = self._search(turn, mask, legal)
        finally:
            self.game.env.pool_clear()
        if pick is None:
            return None
        return {
            "turn": turn,
            "prior": int(prior),
            "pick": pick,
            "samples": self.trials,
            "horizon": self.turns,
            "nodes": self.nodes - before,
            "reason": "break_surround" if SHIELD in ids and SPEAR in ids else "preserve_hp",
            "options": self.options,
        }
