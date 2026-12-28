"""Silent A0 event choices, retaining the established early keys and safer Act 3 route."""

import numpy as np

from .route import EVENTS
from .silent_rest import SilentRest
from .tactics import MARK_OF_THE_BLOOM, SOURCE, VERB


def _event_slot(name, slots, hp, maximum, gold):
    # Slot numbers refer to the original options, even when one is disabled.
    if name == "Forgotten Altar":
        if 0 in slots:  # Offer the Golden Idol.
            return 0
        return 1 if hp > 30 else 2
    if name == "The Cleric":
        return 1 if maximum - hp < 12 else 0
    if name == "The Library":
        return 0 if maximum - hp < 12 else 1
    if name == "Addict":
        return 0 if gold >= 85 else 1
    if name == "Beggar":
        return 0 if gold >= 110 else 1
    if name in ("Purifier", "Ghosts"):
        return 0
    # Commit to the Tome only with room for the full HP cost.
    threshold = {
        "Cursed Tome": 45,
        "Mushrooms": 22,
        "Shining Light": 35,
        "Golden Wing": 15,
        "World of Goop": 20,
    }.get(name)
    if threshold is not None:
        return 0 if hp > threshold else 1
    return None


class SilentRoute(SilentRest):
    kinds = ("MAP", "CAMPFIRE", "EVENT")

    def __init__(
        self, schema, *, event_choices=None, early_elites=False, learned_map=None, ascension=0
    ):
        super().__init__(schema)
        self.ascension = ascension
        self.event = schema.code("decision_kind", "EVENT")
        self.event_choices = event_choices or {}
        self.early_elites = early_elites
        self.learned_map = learned_map

    def _optional_elite(self, obs, prior):
        """Take an adjacent elite with spare HP, preserving the Act I key route."""
        state, s = obs["scalars"], self.s
        act = state[s["act"]]
        hp, maximum = int(state[s["hp"]]), int(state[s["max_hp"]])
        if act not in (1, 2) or hp < 38 or 100 * hp < 69 * maximum:
            return prior

        def path(move, column):
            return int(obs["paths"][SOURCE[move] + 1, self.p[column]])

        def elite(move):
            return self.room[path(move, "symbol")] == "ELITE"

        if elite(prior):
            return prior
        keep_key = act == 1 and not state[s["emerald_key"]] and path(prior, "green_key") == 1
        options = [
            int(a)
            for a in np.flatnonzero(obs["mask"])
            if VERB[a] == "CHOOSE_OPTION"
            and elite(a)
            and (not keep_key or path(a, "green_key") == 1)
        ]
        return max(
            options,
            key=lambda a: (path(a, "end_rest_max"), -path(a, "end_elite_min")),
            default=prior,
        )

    def choose(self, obs, prior):
        state, s = obs["scalars"], self.s
        kind = state[s["decision_kind"]]
        if (
            state[s["ascension"]] != self.ascension
            or not state[s["final_act"]]
            or state[s["obs_overflow"]]
            or VERB[prior] != "CHOOSE_OPTION"
        ):
            return prior
        if kind != self.event and not (kind == self.fire and state[s["act"]] == 4):
            move = super().choose(obs, prior)
            if self.early_elites and kind == self.map:
                move = self._optional_elite(obs, move)
            if self.learned_map and kind == self.map:
                return self.learned_map.choose(obs, move)
            return move
        slots = {
            int(SOURCE[a]): int(a)
            for a in np.flatnonzero(obs["mask"])
            if VERB[a] == "CHOOSE_OPTION"
        }
        if len(slots) < 2:
            return prior
        hp, maximum = int(state[s["hp"]]), int(state[s["max_hp"]])
        if kind == self.event:
            name = EVENTS[state[s["event_id"]]]
            if name in self.event_choices:
                return slots.get(self.event_choices[name], prior)
            slot = _event_slot(name, slots, hp, maximum, int(state[s["gold"]]))
            return slots.get(slot, prior)

        # At the Act 4 fire, Rest is legal even when it cannot recover any HP.
        options = {self.camp[obs["options"][i, 1]]: a for i, a in slots.items()}
        if prior == options.get("RestOption") and (
            hp == maximum or MARK_OF_THE_BLOOM in obs["relics"][:, 0]
        ):
            return options.get("SmithOption", prior)
        return prior
