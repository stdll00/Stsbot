"""Arrange the Heart keys around the Defect's easier early elite fights."""

import numpy as np
from sts_env import vocab_names

from .route import EVENTS, adjust
from .tactics import MARK_OF_THE_BLOOM, SOURCE, VERB

CAMP = ("", *vocab_names()["campfire_option"])


class KeyRoute:
    def __init__(self, rules):
        self.rules = rules
        # Experimental. Forgoing all upgrades for healing reduced Act 4 entries.
        self.keep_healing = False
        self.event = rules.schema.code("decision_kind", "EVENT")
        self.bloom = EVENTS.index("MindBloom")
        schema = rules.schema
        self.path = {c.name: c.offset for c in schema["paths"].columns}
        self.map = schema.code("decision_kind", "MAP")
        self.camp = schema.code("decision_kind", "CAMPFIRE")

    def early(self, obs, i, state, prior):
        """Keep an existing path to the burning elite, or consider a detour."""
        s, p = self.rules.s, self.path
        hp, maximum = state[s["hp"]], state[s["max_hp"]]
        if VERB[prior] != "CHOOSE_OPTION" or state[s["emerald_key"]] or hp * 2 < maximum:
            return prior
        paths = obs["paths"][i]

        def reaches(a):
            return paths[SOURCE[a] + 1, p["green_key"]] == 1

        if reaches(prior):
            return prior
        choices = [
            a for a in np.flatnonzero(obs["mask"][i]) if VERB[a] == "CHOOSE_OPTION" and reaches(a)
        ]
        if not choices:
            return prior

        def score(a):
            path = paths[SOURCE[a] + 1]
            # Favor campfires and optional elites over forced encounters.
            return (
                3 * int(path[p["end_rest_max"]])
                - 3 * int(path[p["end_elite_min"]])
                + int(path[p["end_elite_max"]])
                + int(path[p["early_rest_max"]])
            )

        return max(choices, key=score)

    def fire(self, obs, i, state, prior):
        """Heal before a dangerous stretch. Recall at a healthy fire or the last one."""
        s = self.rules.s
        choices = {
            CAMP[obs["options"][i, SOURCE[a], 1]]: a
            for a in np.flatnonzero(obs["mask"][i])
            if VERB[a] == "CHOOSE_OPTION"
        }
        need_key = not state[s["ruby_key"]]
        missing = state[s["max_hp"]] - state[s["hp"]]
        can_heal = MARK_OF_THE_BLOOM not in obs["relics"][i, :, 0]
        if missing >= 14 and can_heal and (state[s["floor"]] < 49 or not need_key):
            return choices.get("RestOption", prior)
        return choices.get("RecallOption" if need_key else "SmithOption", prior)

    def apply(self, obs, active, actions):
        s = self.rules.s
        state = obs["scalars"]
        act = state[:, s["act"]]
        kind = state[:, s["decision_kind"]]
        # Forcing this detour on A20 cost more Act 1 wins than it saved later.
        early = active & (kind == self.map) & (act == 1) & (state[:, s["ascension"]] == 0)
        for i in np.flatnonzero(early):
            actions[i] = self.early(obs, i, state[i], actions[i])
        third = active & (act == 3)
        if self.keep_healing:
            # At Mind Bloom take the boss fight instead of losing all future healing.
            bloom = third & (kind == self.event) & (state[:, s["ascension"]] == 20)
            for i in np.flatnonzero(bloom & (state[:, s["event_id"]] == self.bloom)):
                if VERB[actions[i]] == "CHOOSE_OPTION" and SOURCE[actions[i]] == 1:
                    for a in np.flatnonzero(obs["mask"][i]):
                        if VERB[a] == "CHOOSE_OPTION" and SOURCE[a] == 0:
                            actions[i] = a
                            break
        for i in np.flatnonzero(third & (kind == self.map)):
            actions[i] = adjust(self.rules, obs, i, "MAP", state[i], actions[i])
        for i in np.flatnonzero(third & (kind == self.camp)):
            actions[i] = self.fire(obs, i, state[i], actions[i])
