"""Protect scaling cards and fill gaps in an orb engine after Act 1."""

import numpy as np

from .defect_city import (
    FROST,
    deck_counts,
    endgame_weights,
    features,
    learned_weights,
    offers,
    recommend,
)
from .tactics import CARDS, RELICS, SOURCE, VERB

PURGE = (
    "Normality",
    "Regret",
    "Pain",
    "Doubt",
    "Shame",
    "Decay",
    "Writhe",
    "Injury",
    "Clumsy",
    "Parasite",
    "Strike_B",
)
POWERS = (
    "Echo Form",
    "Static Discharge",
    "Self Repair",
    "Buffer",
    "Loop",
    "Biased Cognition",
    "Defragment",
    "Electrodynamics",
    "Capacitor",
    "Creative AI",
    "Hello World",
)
SHOP_RELICS = (
    "DataDisk",
    "Runic Capacitor",
    "Mummified Hand",
    "FossilizedHelix",
    "Incense Burner",
    "Torii",
    "TungstenRod",
    "Bird Faced Urn",
    "Pantograph",
    "Emotion Chip",
)


class DeckBuilder:
    def __init__(self, schema):
        self.schema = schema
        self.beyond_support = True
        self.city_draft = True
        # The A20 fit did not increase Heart kills out of fold. Keep it opt-in.
        self.heart_draft = False
        self.heart_relics = False
        self.boss_relic = schema.code("decision_kind", "BOSS_RELIC")
        self.shop_ascension = 0
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.deck = schema.code("loc", "DECK")
        self.shop = schema.code("decision_kind", "SHOP")
        self.select = schema.code("decision_kind", "DECK_SELECT")
        self.reward = schema.code("decision_kind", "CARD_REWARD")

    def relic(self, obs, i, prior):
        """Keep potion use, skips and the student choice outside specific deck needs."""
        if VERB[prior] != "CHOOSE_OPTION":
            return prior
        state = obs["scalars"][i]
        deck = deck_counts(obs["cards"][i], self.deck)
        if deck.total() != state[self.s["deck_size"]]:
            return prior
        options = {
            RELICS[obs["options"][i, SOURCE[a], 1]]: a
            for a in np.flatnonzero(obs["mask"][i])
            if VERB[a] == "CHOOSE_OPTION"
        }
        if deck["Strike_B"] + deck["Defend_B"] >= 5 and "Pandora's Box" in options:
            return options["Pandora's Box"]
        if state[self.s["act"]] != 2:
            return prior
        items = {RELICS[k] for k in obs["relics"][i, :, 0] if k}
        # Pyramid can clog the hand on three energy. Favor an extra energy
        # source that still allows potions and more than six cards per turn.
        if "Runic Pyramid" in items and state[self.s["energy_master"]] <= 3:
            for name in (
                "Fusion Hammer",
                "Nuclear Battery",
                "Cursed Key",
                "Busted Crown",
                "SlaversCollar",
            ):
                if name in options:
                    return options[name]
        # Preserve the costs of the existing orb engine and grow its slots.
        focus = deck["Defragment"] or deck["Biased Cognition"] or "DataDisk" in items
        if (
            prior == options.get("Snecko Eye")
            and "Inserter" in options
            and (focus or deck["Consume"])
        ):
            return options["Inserter"]
        return prior

    def purchase(self, obs, i, legal, cards, deck, prior):
        """Spend late gold on scaling, defense and removing weak draws."""
        if prior in (cards.get("Defragment"), cards.get("Biased Cognition")):
            return prior
        items = {}
        purge = None
        for a in legal:
            if VERB[a] != "CHOOSE_OPTION":
                continue
            kind, content = obs["options"][i, SOURCE[a], :2]
            if kind == self.schema.code("option_kind", "SHOP_RELIC"):
                items[RELICS[content]] = a
            if kind == self.schema.code("option_kind", "SHOP_PURGE"):
                purge = a
        want = SHOP_RELICS
        if deck["Biased Cognition"]:
            want += ("OrangePellets", "ClockworkSouvenir")
        for name in want:
            if name in items:
                return items[name]
        if "Apotheosis" in cards:
            return cards["Apotheosis"]
        if purge is not None and any(deck[c] for c in PURGE):
            return purge
        return prior

    def choose(self, obs, i, prior):
        state = obs["scalars"][i]
        kind = state[self.s["decision_kind"]]
        pool = obs["cards"][i]
        legal = np.flatnonzero(obs["mask"][i])
        cards = {CARDS[pool[SOURCE[a], 0]]: a for a in legal if VERB[a] == "SELECT_CARD"}
        third_shop = (
            kind == self.shop
            and state[self.s["act"]] == 3
            and state[self.s["ascension"]] == self.shop_ascension
        )
        if not cards and not third_shop:
            return prior

        def prefer(order):
            return next((cards[x] for x in order if x in cards), prior)

        if kind == self.select:
            purpose = self.schema.enums["select_purpose"][state[self.s["select_purpose"]]]
            if VERB[prior] == "SELECT_CARD" and purpose in ("REMOVE", "TRANSFORM"):
                return prefer(PURGE)
            return prior
        if kind == self.reward and (
            VERB[prior] not in ("SELECT_CARD", "SKIP") or not (VERB[legal] == "SKIP").any()
        ):
            return prior
        deck = deck_counts(pool, self.deck)
        if deck.total() != state[self.s["deck_size"]]:
            return prior
        frost = sum(deck[c] for c in FROST)
        focus = deck["Biased Cognition"] + deck["Defragment"]
        order = ["Defragment", "Biased Cognition"]
        if not deck["Echo Form"]:
            order.append("Echo Form")
        if not deck["Electrodynamics"]:
            order.append("Electrodynamics")
        if not deck["Chill"]:
            order.append("Chill")
        if frost < 2:
            order.append("Glacier")
        if not deck["Capacitor"] and (focus or frost >= 2):
            order.append("Capacitor")
        if deck["Biased Cognition"] and not deck["Core Surge"]:
            order.append("Core Surge")
        if not focus and not deck["Creative AI"]:
            order.append("Creative AI")
        # Preserve the student's extra copies of scaling cards before adding support.
        protected = (
            "Echo Form",
            "Electrodynamics",
            "Chill",
            "Glacier",
            "Capacitor",
            "Core Surge",
            "Creative AI",
        )
        original = CARDS[pool[SOURCE[prior], 0]] if VERB[prior] == "SELECT_CARD" else None
        if (
            self.beyond_support
            and state[self.s["act"]] == 3
            and state[self.s["ascension"]] == 0
            and original not in protected
        ):
            order.extend(("Seek", "Buffer"))
            if focus and frost < 4:
                order.extend(("Glacier", "Coolheaded"))
            if frost < 2:
                order.extend(("Coolheaded", "Cold Snap"))
            if not deck["Self Repair"] and state[self.s["floor"]] < 44:
                order.append("Self Repair")
            if not deck["Loop"] and frost >= 2:
                order.append("Loop")
            if not deck["Storm"] and sum(deck[c] for c in POWERS) >= 5:
                order.append("Storm")
            if not deck["White Noise"]:
                order.append("White Noise")
        chosen = prefer(order)
        if third_shop:
            return self.purchase(obs, i, legal, cards, deck, chosen)
        if kind == self.reward and state[self.s["floor"]] == 33 and state[self.s["act"]] == 2:
            level = state[self.s["ascension"]]
            if self.city_draft and level == 0:
                weights = learned_weights()
            elif self.heart_draft and level == 20:
                weights = endgame_weights()
            else:
                return chosen
            design = features(offers(obs, i), chosen, deck, state[self.s["energy_master"]])
            return recommend(design, chosen, weights)
        return chosen

    def apply(self, obs, active, actions):
        state = obs["scalars"]
        kind = state[:, self.s["decision_kind"]]
        if self.heart_relics:
            offers = active & (kind == self.boss_relic) & (state[:, self.s["ascension"]] == 20)
            for i in np.flatnonzero(offers):
                actions[i] = self.relic(obs, i, actions[i])
        eligible = active & (state[:, self.s["act"]] >= 2) & (state[:, self.s["act"]] <= 3)
        for i in np.flatnonzero(
            eligible & ((kind == self.reward) | (kind == self.shop) | (kind == self.select))
        ):
            actions[i] = self.choose(obs, i, actions[i])
