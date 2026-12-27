"""Opt-in Silent route and campfire choices for low ascension runs."""

import numpy as np
from sts_env import vocab_names

from .tactics import MARK_OF_THE_BLOOM, SOURCE, VERB


class SilentRest:
    """Take keys earlier when affordable, keeping the last bonfire available to heal."""

    def __init__(self, schema, *, emerald=True, ruby=True, safe=True):
        self.emerald, self.ruby, self.safe = emerald, ruby, safe
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.p = {c.name: c.offset for c in schema["paths"].columns}
        self.map = schema.code("decision_kind", "MAP")
        self.fire = schema.code("decision_kind", "CAMPFIRE")
        self.room = schema.enums["room_symbol"]
        self.camp = ("", *vocab_names()["campfire_option"])

    def choose(self, obs, prior):
        state, s = obs["scalars"], self.s
        kind = state[s["decision_kind"]]
        if (
            kind not in (self.map, self.fire)
            or not state[s["final_act"]]
            or state[s["obs_overflow"]]
            or VERB[prior] != "CHOOSE_OPTION"
        ):
            return prior
        act, floor = state[s["act"]], state[s["floor"]]
        hp, maximum = int(state[s["hp"]]), int(state[s["max_hp"]])
        choices = [int(a) for a in np.flatnonzero(obs["mask"]) if VERB[a] == "CHOOSE_OPTION"]
        if kind == self.map:
            if len(choices) <= 1:
                return prior
            paths = obs["paths"]
            p = self.p

            def value(a, col):
                return int(paths[SOURCE[a] + 1, p[col]])

            if self.emerald and act == 1 and not state[s["emerald_key"]]:
                # The first act usually has spare health. Preserve access to the
                # burning elite while healthy, without committing a weak deck.
                if hp * 5 < maximum * 3 or value(prior, "green_key") != 2:
                    return prior
                reachable = [a for a in choices if value(a, "green_key") == 1]
                if reachable:
                    return min(
                        reachable,
                        key=lambda a: (
                            value(a, "end_elite_min"),
                            -value(a, "end_rest_max"),
                            value(a, "rest_monster_min"),
                        ),
                    )
            if self.safe and act == 3 and state[s["emerald_key"]]:
                # Once the burning elite is cleared, avoid optional elites and
                # prefer paths that offer more opportunities for healing.
                def score(a):
                    room = self.room[value(a, "symbol")]
                    return (
                        -8 * value(a, "end_elite_min")
                        + 3 * value(a, "end_rest_max")
                        - value(a, "end_monster_min")
                        + 3 * (room == "REST")
                        - 3 * (room == "ELITE")
                        + (room == "SHOP" and state[s["gold"]] >= 100)
                    )

                return max(choices, key=lambda a: (score(a), a == prior))
            return prior

        options = {self.camp[obs["options"][SOURCE[a], 1]]: a for a in choices}
        # Recall can replace a partial heal at the end of Act I, or use a
        # surplus fire in Act II without affecting the final Act II fire.
        spare = (floor == 15 and hp * 4 >= maximum * 3) or (
            act == 2 and floor < 32 and maximum - hp < 10
        )
        if self.ruby and spare and not state[s["ruby_key"]] and "RecallOption" in options:
            return options["RecallOption"]
        if self.safe and act == 3:
            if not state[s["ruby_key"]] and floor >= 49:
                return prior
            if (
                maximum - hp >= (12 if floor == 49 else 20)
                and MARK_OF_THE_BLOOM not in obs["relics"][:, 0]
            ):
                return options.get("RestOption", prior)
        return prior
