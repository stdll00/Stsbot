"""Defect combat search and deck selection for sustained orb damage and block."""

from collections import Counter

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
        if self.ascent:
            # Even an empty slot has an orb ID. Reward permanent extra capacity
            # and preserve HP while waiting for powers and Frost to come online.
            value += 8 * np.count_nonzero(ids, axis=1)
            state = out["scalars"]
            value += 1.1 * state[:, self.s["hp"]]
            # During the double boss and Act 4, protect HP and favor
            # sustained Lightning damage. Do not spend Focus too early.
            act = state[:, self.s["act"]]
            late = ((act == 3) & (state[:, self.s["room_kind"]] == self.boss)) | (act == 4)
            if late.any():
                stacks = ((p[:, :, 1] == self.powers["Bias"]) * p[:, :, 2]).sum(1)
                value += late * (
                    2 * state[:, self.s["hp"]]
                    + 1.5 * (orbs[:, :, 1] * (ids == self.lightning)).sum(1)
                    - (orbs[:, :, 1] * (ids == self.frost)).sum(1)
                    - 2 * np.minimum(remaining, 250) * stacks
                )
            if self.adaptive:
                # Against the Heart a single Buffer charge can stop an entire
                # heavy hit. Preserve it by blocking Beat of Death first.
                heart = (act == 4) & (state[:, self.s["room_kind"]] == self.boss)
                if heart.any():
                    buffer = (p[:, :, 0] == 0) & (p[:, :, 1] == self.powers["Buffer"])
                    value += 15 * heart * (buffer * p[:, :, 2]).sum(1)
                # A full board of Frost can block every hit yet still lose to
                # the turn cap. Shift toward damage over turns 12 through 17.
                turns = state[:, self.s["turn"]]
                if (turns >= 12).any():
                    urgency = np.clip((turns - 11) / 6, 0, 1)
                    lightning = (orbs[:, :, 1] * (ids == self.lightning)).sum(1)
                    frost = (orbs[:, :, 1] * (ids == self.frost)).sum(1)
                    value += urgency * (2 * lightning - 3.5 * frost)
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
        if rules.ascent:
            for name in (
                "Inserter",
                "Nuclear Battery",
                "SlaversCollar",
                "Fusion Hammer",
                "Cursed Key",
                "Sozu",
                "Velvet Choker",
            ):
                if name in offers:
                    return offers[name]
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
    if rules.ascent:
        return _ascent_draft(rules, obs, i, kind, state, fallback, choices, offers)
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


def _ascent_draft(rules, obs, i, kind, state, fallback, choices, offers):
    """Keep a focused orb deck after a large transform, but allow early attacks."""
    if kind == "DECK_SELECT":
        purpose = rules.schema.enums["select_purpose"][state[rules.s["select_purpose"]]]
        if purpose == "UPGRADE":
            order = (
                "Defragment",
                "Loop",
                "Seek",
                "Static Discharge",
                "Buffer",
                "Biased Cognition",
                "Chill",
                "Capacitor",
                "Zap",
                "Dualcast",
                "Coolheaded",
                "Rainbow",
                "Darkness",
            )
        elif purpose in ("REMOVE", "TRANSFORM"):
            order = (
                "Regret",
                "Pain",
                "Doubt",
                "Normality",
                "Shame",
                "Decay",
                "Injury",
                "Parasite",
                "Clumsy",
                "Reprogram",
                "Hyperbeam",
                "Gash",
                "Strike_B",
                "Scrape",
                "All For One",
                "Blizzard",
                "Barrage",
                "Defend_B",
            )
        elif purpose in ("BOTTLE", "DUPLICATE"):
            order = (
                "Defragment",
                "Echo Form",
                "Seek",
                "Glacier",
                "Loop",
                "Chill",
                "Creative AI",
                "Electrodynamics",
            )
        else:
            return fallback
        return next((offers[k] for k in order if k in offers), fallback)

    cards = obs["cards"][i]
    deck = Counter()
    for card in cards[cards[:, 1] == rules.schema.code("loc", "DECK")]:
        deck[CARDS[card[0]]] += int(card[3])
    relics = {RELICS[r] for r in obs["relics"][i, :, 0] if r}
    act = state[rules.s["act"]]
    # Core Surge and the two relics can prevent or remove Bias so that Focus
    # still protects the player on the later turns of a long boss fight.
    scaling = deck["Defragment"] or deck["Biased Cognition"] or "DataDisk" in relics
    frost = sum(deck[c] for c in ("Glacier", "Coolheaded", "Cold Snap", "Chill", "Rainbow"))
    standard = ("Seek", "Defragment", "Echo Form", "Glacier", "Loop", "Chill", "Buffer")
    conditional = {
        "Core Surge": deck["Biased Cognition"] > 0,
        "Biased Cognition": "OrangePellets" in relics
        or "ClockworkSouvenir" in relics
        or deck["Core Surge"] > 0
        or not scaling,
        "Capacitor": scaling and frost >= 2 and not deck["Capacitor"],
        "Electrodynamics": not deck["Electrodynamics"],
        "Self Repair": not deck["Self Repair"] and act < 3,
        "Coolheaded": frost < 4,
        "Static Discharge": not deck["Static Discharge"],
        "Creative AI": not deck["Creative AI"] and not scaling,
        "Rainbow": not deck["Rainbow"] and frost < 3,
        "Cold Snap": frost < 2,
        "Ball Lightning": not (deck["Ball Lightning"] or deck["Electrodynamics"]) and act == 1,
        "Doom and Gloom": not (deck["Doom and Gloom"] or deck["Electrodynamics"]) and act == 1,
        "Reinforced Body": not deck["Reinforced Body"],
        "BootSequence": not deck["BootSequence"],
    }
    order = (*standard, *(k for k, v in conditional.items() if v))
    if kind == "SHOP":
        option = rules.schema.code("option_kind", "SHOP_RELIC")
        items = {
            RELICS[obs["options"][i, SOURCE[a], 1]]: a
            for a in choices
            if obs["options"][i, SOURCE[a], 0] == option
        }
        for name in (
            "DataDisk",
            "Runic Capacitor",
            "Incense Burner",
            "FossilizedHelix",
            "Mummified Hand",
            "Bird Faced Urn",
            "ClockworkSouvenir",
            "OrangePellets",
            "Thread and Needle",
            "Calipers",
            "Cables",
            "Bag of Preparation",
            "Anchor",
            "HornCleat",
            "Torii",
            "TungstenRod",
        ):
            if name in items:
                return items[name]
    elif "Pandora's Box" in relics or state[rules.s["deck_size"]] >= 18:
        fallback = next((a for a in np.flatnonzero(obs["mask"][i]) if VERB[a] == "SKIP"), fallback)
    return next((offers[k] for k in order if k in offers), fallback)
