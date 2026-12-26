import numpy as np


class BoxPlan:
    """Keep only high-impact pickups after a Neow Pandora's Box swap."""

    def __init__(self, meta, verbs, sources, mode, *, attack_ids=()):
        if mode not in ("mild", "tight", "purge", "balanced", "slime"):
            raise ValueError("Unknown opening preference")
        self.v = meta["v"]
        self.enums = meta["enums"]
        self.verbs = verbs
        self.sources = sources
        self.deck_loc = self.enums["loc"].index("DECK")
        self.mode = mode
        self.attack_ids = frozenset(attack_ids)
        if mode == "slime" and not self.attack_ids:
            raise ValueError("Slime Boss trial requires simulator attack types")
        self.box = self.v["relic"].index("Pandora's Box")

    def choose(self, obs, prior):
        s = obs["scalars"]
        if s[31] or s[3] > 52 or obs["relics"][0, 0] != self.box:
            return None
        kind = self.enums["decision_kind"][s[0]]
        if kind not in ("CARD_REWARD", "SHOP", "DECK_SELECT"):
            return None
        relics = {self.v["relic"][r[0]] for r in obs["relics"] if r[0]}
        if relics.intersection({"Snecko Eye", "Velvet Choker"}):
            return None
        cards = obs["cards"]
        deck = {}
        for r in cards[cards[:, 1] == self.deck_loc]:
            name = self.v["card"][r[0]]
            deck[name] = deck.get(name, 0) + int(r[3])
        if not deck or sum(deck.values()) != s[33]:
            return None
        verb = self.verbs[prior]
        legal = np.flatnonzero(obs["mask"])
        offered = {
            a: self.v["card"][cards[self.sources[a], 0]]
            for a in legal
            if self.verbs[a] == "SELECT_CARD"
        }
        old = offered.get(prior)

        def pick(action, why):
            if action == prior:
                return None
            return {
                "action": int(action),
                "prior": int(prior),
                "changed": True,
                "boxPlan": why,
                "card": offered.get(action, old),
            }

        if kind == "DECK_SELECT":
            if s[23] or not old:
                return None
            purpose = self.enums["select_purpose"][s[20]]
            if purpose == "UPGRADE" and old not in ("Vault", "Scrawl", "TalkToTheHand"):
                for a, name in offered.items():
                    if name == "Eruption" and not cards[self.sources[a], 4]:
                        return pick(a, "smith")
            return None
        shop = kind == "SHOP"
        if shop and verb != "SKIP":
            return None
        core = (
            "Adaptation",
            "Tantrum",
            "FearNoEvil",
            "InnerPeace",
            "TalkToTheHand",
            "MentalFortress",
            "Scrawl",
            "Vault",
            "Wallop",
            "EmptyMind",
        )
        blocked = old in ("Vault", "Scrawl", "TalkToTheHand", "Tantrum") and not deck.get(old)
        if not blocked:
            for name in core:
                if deck.get(name):
                    continue
                if name == "InnerPeace" and "FearNoEvil" in deck:
                    continue
                if name == "EmptyMind" and "Adaptation" not in deck:
                    continue
                if shop and name in ("Wallop", "EmptyMind"):
                    continue
                for a, k in offered.items():
                    if name == k:
                        return pick(a, "add")
        if shop:
            if s[33] >= 13 and self.mode == "purge":
                for a in legal:
                    if (
                        self.verbs[a] == "CHOOSE_OPTION"
                        and self.enums["option_kind"][obs["options"][self.sources[a], 0]]
                        == "SHOP_PURGE"
                    ):
                        return pick(a, "purge")
            return None
        if not old or s[33] < (11 if self.mode != "mild" else 14):
            return None
        if old in core and (
            not deck.get(old)
            or (deck.get(old) == 1 and old in ("Vault", "TalkToTheHand", "Tantrum", "Adaptation"))
        ):
            return None
        if old in (
            "LessonLearned",
            "DeusExMachina",
            "Omniscience",
            "Apotheosis",
            "Ritual Dagger",
        ) and not deck.get(old):
            return None
        if (
            s[3] < 16
            and s[33] < 14
            and old
            in (
                "CutThroughFate",
                "EmptyFist",
                "CarveReality",
                "WheelKick",
                "BowlingBash",
                "Conclude",
                "SashWhip",
            )
            and not deck.get(old)
        ):
            return None
        # Preserve the previous policy's first copy of an attack against Slime Boss.
        # Never force an extra pickup or override a higher-priority stance card.
        if (
            self.mode == "slime"
            and s[2] == 1
            and self.v["encounter"][s[37]] == "Slime Boss"
            and not deck.get(old)
            and cards[self.sources[prior], 0] in self.attack_ids
        ):
            return None
        if self.mode == "balanced" and s[2] == 1 and not deck.get(old):
            # Keep the basic tools for surviving Act I even when the final
            # stance cycle would prefer fewer cards. Only count printed stats.
            incoming = cards[self.sources[prior]]
            owned = cards[cards[:, 1] == self.deck_loc]
            cheap = (owned[:, 5] >= 0) & (owned[:, 5] <= 1)
            for column, minimum in ((9, 4), (7, 6)):  # base_block, base_damage
                available = owned[cheap & (owned[:, column] >= minimum), 3].sum()
                if incoming[column] >= minimum and available < 2:
                    return None
        for a in legal:
            if self.verbs[a] == "SKIP":
                return pick(a, "skip")
        return None
