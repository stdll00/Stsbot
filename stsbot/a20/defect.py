"""Defect combat search and deck selection for sustained orb damage and block."""

import numpy as np
from sts_env import vocab_names

from .tactics import CARDS, RELICS, SOURCE, VERB
from .turn import TurnSearch


class DefectSearch(TurnSearch):
    def __init__(self, games):
        super().__init__(games)
        self.dark = vocab_names()["orb"].index("Dark") + 1
        self.plasma = vocab_names()["orb"].index("Plasma") + 1
        self.monster_hp = games.schema.col("monsters", "hp")
        # Index by owner (player vs enemy), then power. Each stack is
        # scored once per candidate, even when the line takes several plays.
        self.weights = np.zeros((2, len(self.powers) + 1))
        for name, w in {
            "Strength": 2,
            "Dexterity": 5,
            "Focus": 12,
            "Bias": -12,
            "Buffer": 20,
            "Repair": 2.8,
            "Echo Form": 44,
            "Electro": -16,  # The active flag is stored as -1 by the engine.
            "Loop": 9,
            "StaticDischarge": 16,
            "Creative AI": 29,
            "Heatsink": 7,
            "Storm": 6,
            "EnergizedBlue": 5,
            "Artifact": 2,
            "Draw": 5,
        }.items():
            self.weights[0, self.powers[name]] = w
        for name, w in {
            "Vulnerable": 2,
            "Weakened": 4,
            "Strength": -4,
            "Ritual": -4,
            "Thorns": -2,
        }.items():
            self.weights[1, self.powers[name]] = w

    def _potential(self, out):
        p = out["powers"]
        value = (self.weights[(p[:, :, 0] != 0).astype(int), p[:, :, 1]] * p[:, :, 2]).sum(1)
        orbs = out["orbs"]
        ids = orbs[:, :, 0]
        value += (
            orbs[:, :, 1]
            * (
                (ids == self.lightning) * 2.4
                + (ids == self.frost) * 4.0
                + (ids == self.plasma) * 11
            )
        ).sum(1)
        value += (orbs[:, :, 2] * (ids == self.dark) * 0.8).sum(1)
        # Biased Cognition loses Focus each turn unless Artifact prevented
        # Bias. Holding the card matters most against high-HP enemies.
        remaining = out["monsters"][:, :, self.monster_hp].sum(1)
        bias = (p[:, :, 1] == self.powers["Bias"]).any(1)
        value -= np.minimum(remaining * 0.5, 95) * bias
        return value + 0.9 * out["scalars"][:, self.s["hp"]]


# The first 19 are also shop targets. Extend to 28 for late rewards and
# accept additional attacks and block cards during Act 1.
ORDER = (
    "Electrodynamics",
    "Biased Cognition",
    "Defragment",
    "Glacier",
    "Echo Form",
    "Self Repair",
    "Buffer",
    "Static Discharge",
    "Ball Lightning",
    "Cold Snap",
    "Sunder",
    "Core Surge",
    "Doom and Gloom",
    "Chill",
    "Seek",
    "Creative AI",
    "Rainbow",
    "Loop",
    "Coolheaded",
    "Go for the Eyes",
    "White Noise",
    "Reinforced Body",
    "Sweeping Beam",
    "BootSequence",
    "Chaos",
    "Beam Cell",
    "Steam",
    "Compile Driver",
    "FTL",
    "Darkness",
    "Hologram",
    "Capacitor",
    "Conserve Battery",
    "Auto Shields",
    "Leap",
    "Rip and Tear",
    "Streamline",
    "Lockon",
    "Rebound",
)


def route(rules, obs, i, kind, state, fallback):
    """Refine expedition choices, keeping its key priorities in Act 3."""
    if kind not in ("CARD_REWARD", "DECK_SELECT", "SHOP", "MAP", "BOSS_RELIC", "CAMPFIRE"):
        return fallback
    s = rules.s
    act = state[s["act"]]
    legal = np.flatnonzero(obs["mask"][i])
    choices = [a for a in legal if VERB[a] == "CHOOSE_OPTION"]
    if kind == "CAMPFIRE":
        if state[s["floor"]] not in (15, 32) or state[s["max_hp"]] - state[s["hp"]] < 11:
            return fallback
        return next(
            (a for a in choices if rules.camp[obs["options"][i, SOURCE[a], 1]] == "RestOption"),
            fallback,
        )
    if kind == "MAP":
        if act > 2 or not choices:
            return fallback

        def score(a):
            p = obs["paths"][i, SOURCE[a] + 1]

            def path(field):
                return int(p[rules.schema.col("paths", field)])

            symbol = rules.schema.enums["room_symbol"][path("symbol")]
            if act == 2:
                return (
                    {
                        "SHOP": 2 if state[s["gold"]] >= 95 else 0,
                        "REST": 5,
                        "EVENT": 2,
                        "ELITE": -12,
                        "EMERALD": -12,
                    }.get(symbol, 0)
                    + 2.4 * path("end_rest_max")
                    - 8.0 * path("end_elite_min")
                    - 0.65 * path("end_monster_min")
                )
            return (
                {
                    "SHOP": 2 if state[s["gold"]] >= 110 else -2,
                    "REST": 5,
                    "EVENT": 1,
                    "ELITE": -4,
                    "EMERALD": -4,
                }.get(symbol, 0)
                + 1.6 * path("end_rest_max")
                - 1.2 * path("end_elite_min")
                + 0.15 * path("end_monster_max")
            )

        return max(choices, key=score)
    if kind == "BOSS_RELIC":
        offers = {RELICS[obs["options"][i, SOURCE[a], 1]]: a for a in choices}
        return next(
            (
                offers[k]
                for k in (
                    "Nuclear Battery",
                    "Fusion Hammer",
                    "Cursed Key",
                    "Pandora's Box",
                    "Sozu",
                    "SlaversCollar",
                    "Inserter",
                    "Astrolabe",
                    "Ectoplasm",
                    "Calling Bell",
                    "Tiny House",
                    "Empty Cage",
                )
                if k in offers
            ),
            fallback,
        )
    cards = obs["cards"][i]
    offers = {CARDS[cards[SOURCE[a], 0]]: a for a in legal if VERB[a] == "SELECT_CARD"}
    if kind == "DECK_SELECT":
        if state[s["select_purpose"]] != rules.schema.code("select_purpose", "UPGRADE"):
            return fallback
        order = (
            "Defragment",
            "Biased Cognition",
            "Static Discharge",
            "Zap",
            "Loop",
            "Dualcast",
            "Glacier",
            "Seek",
            "Sunder",
            "Cold Snap",
            "Ball Lightning",
            *ORDER,
        )
    elif kind == "SHOP":
        order = ORDER[:19]
    else:
        order = ORDER[:28] if act > 1 else ORDER
    return next((offers[k] for k in order if k in offers), fallback)
