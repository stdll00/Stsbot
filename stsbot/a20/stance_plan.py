"""Watcher card decisions when the stance engine is one or two steps away."""

import numpy as np


class StancePlan:
    """Extend the v1.14 choice without replacing key, relic, or potion decisions."""

    def __init__(self, meta, verbs, sources, mode="both"):
        if mode not in ("setup", "trim", "both", "guard", "light"):
            raise ValueError("Unknown Watcher plan")
        self.setup = mode != "trim"
        self.trim = mode in ("trim", "both", "light")
        self.require_rush = mode in ("guard", "light")
        self.v = meta["v"]
        self.enums = meta["enums"]
        self.verbs = verbs
        self.sources = sources
        self.deck_loc = self.enums["loc"].index("DECK")

    @staticmethod
    def describe(deck, lotus=False):
        def n(name):
            return deck.get(name, 0) + deck.get(name + "+", 0)

        fast = bool(n("Tantrum") or deck.get("Eruption+", 0))
        calm = bool(n("InnerPeace") or n("FearNoEvil"))
        wrath_cost = 1 if fast else 2 if n("Eruption") else 99
        calm_cost = 1 if calm else 2 if n("Vigilance") else 99
        gap = wrath_cost + calm_cost - 2 - int(lotus)
        return {
            "rush": bool(n("Adaptation")),
            "guard": bool(n("TalkToTheHand") or n("MentalFortress")),
            "fast": fast,
            "calm": calm,
            "balanced": gap <= 0,
            "smith": gap == 1 and not fast and bool(deck.get("Eruption")),
        }

    def choose(self, obs, prior):
        state = obs["scalars"]
        kind = self.enums["decision_kind"][state[0]]
        if state[31] or kind not in ("CARD_REWARD", "SHOP", "DECK_SELECT"):
            return None
        verb = self.verbs[prior]
        if verb not in ("SELECT_CARD", "SKIP"):
            return None
        cards = obs["cards"]
        deck = {}
        for row in cards[cards[:, 1] == self.deck_loc]:
            name = self.v["card"][row[0]] + ("+" if row[4] else "")
            deck[name] = deck.get(name, 0) + int(row[3])
        size = sum(deck.values())
        if not size or size != state[33]:
            return None
        relics = {self.v["relic"][r[0]] for r in obs["relics"] if r[0]}
        if "Snecko Eye" in relics or "Velvet Choker" in relics:
            return None
        profile = self.describe(deck, "VioletLotus" in relics)
        rush, guard = profile["rush"], profile["guard"]
        fast, calm = profile["fast"], profile["calm"]
        ready = profile["balanced"]
        prepared = ready or profile["smith"]
        building = (rush and (fast or calm or prepared)) or (guard and prepared)
        legal = np.flatnonzero(obs["mask"])
        offered = {}
        keys = {}
        for a in legal:
            if self.verbs[a] == "SELECT_CARD":
                row = cards[self.sources[a]]
                offered[a] = self.v["card"][row[0]]
                keys[a] = offered[a] + ("+" if row[4] else "")
        old = offered.get(prior, "")
        if kind != "DECK_SELECT" and old in (
            "Scrawl",
            "Vault",
            "Tantrum",
            "TalkToTheHand",
            "Wallop",
            "FearNoEvil",
        ):
            return None

        def pick(a, why):
            if a == prior:
                return None
            return {
                "action": int(a),
                "prior": int(prior),
                "changed": True,
                "stancePlan": why,
                "card": offered.get(a, old),
            }

        if kind == "DECK_SELECT":
            if not old or state[23]:
                return None
            purpose = self.enums["select_purpose"][state[20]]
            if self.setup and purpose == "UPGRADE" and rush and profile["smith"]:
                for a, key in keys.items():
                    if key == "Eruption":
                        return pick(a, "upgrade")
            if self.trim and purpose == "REMOVE":
                if self.v["event"][state[38]] == "Bonfire Elementals":
                    return None
                core = (
                    "Eruption",
                    "Vigilance",
                    "InnerPeace",
                    "FearNoEvil",
                    "Tantrum",
                    "Adaptation",
                    "MentalFortress",
                    "TalkToTheHand",
                    "Vault",
                    "Scrawl",
                )
                if old in core or (building and old == "Defend_P" and state[2] >= 2):
                    for a, key in keys.items():
                        if key == "Strike_P":
                            return pick(a, "preserve")
            return None

        shop = kind == "SHOP"
        if shop and verb != "SKIP":
            return None
        if self.setup and size < 24:
            candidates = []
            for a, name in offered.items():
                if name == "Adaptation" and not rush and (prepared or (guard and fast)):
                    candidates.append((4, -int(a), "rush"))
                if name == "InnerPeace" and not calm and (rush or (fast and guard)):
                    candidates.append((3, -int(a), "calm"))
                if (
                    name == "MentalFortress"
                    and not guard
                    and (rush or (not self.require_rush and fast and calm))
                ):
                    candidates.append((2, -int(a), "guard"))
                if rush and not ready:
                    if name == "Tantrum" and not fast:
                        candidates.append((3, -int(a), "wrath"))
                    if name == "FearNoEvil" and not calm:
                        candidates.append((3, -int(a), "calm"))
            if candidates:
                _, neg, reason = max(candidates)
                return pick(-neg, reason)

        if not self.trim or not building or state[2] < 2 or (self.require_rush and not rush):
            return None
        if shop:
            if deck.get("Strike_P") and size >= 15:
                for a in legal:
                    if self.verbs[a] == "CHOOSE_OPTION":
                        option = obs["options"][self.sources[a], 0]
                        if self.enums["option_kind"][option] == "SHOP_PURGE":
                            return pick(a, "purge")
            return None
        extras = (
            "BowlingBash",
            "FlyingSleeves",
            "FollowUp",
            "Consecrate",
            "EmptyFist",
            "FlurryOfBlows",
            "JustLucky",
            "Crescendo",
            "Protect",
            "SandsOfTime",
        )
        if self.require_rush:
            extras += ("Conclude", "CarveReality", "SashWhip", "Weave")
        duplicate = deck.get(old, 0) + deck.get(old + "+", 0)
        if old in extras and (duplicate or (self.require_rush and ready)):
            for a in legal:
                if self.verbs[a] == "SKIP":
                    return pick(a, "skip")
        return None
