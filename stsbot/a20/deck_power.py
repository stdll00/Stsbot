"""Public deck and combat observations used by the optional v1.14 policy."""

import numpy as np


class DeckPower:
    """Evaluate marginal combinations, not the price or general rank of each card."""

    def __init__(self, meta, hero, verbs, sources, *, require_cycle=True):
        self.require_cycle = require_cycle
        self.hero = hero
        self.cards = meta["v"]["card"]
        self.relics = meta["v"]["relic"]
        self.powers = meta["v"]["power"]
        self.kind = meta["enums"]["decision_kind"]
        self.purpose = meta["enums"]["select_purpose"]
        self.deck_loc = meta["enums"]["loc"].index("DECK")
        self.sources = sources
        self.verbs = verbs

    @staticmethod
    def evaluate(hero, deck, relics):
        """One point represents a missing enabler. Bonuses require working partners."""

        def n(name):
            return deck.get(name, 0) + deck.get(name + "+", 0)

        if hero == "silent":
            image = n("After Image")
            discard = n("Acrobatics") + n("Calculated Gamble") + n("Prepared")
            volume = n("Blade Dance") + n("Cloak And Dagger") + discard
            draw = n("Reflex")
            energy = n("Tactician")
            return {
                # Two copies can supply two block per play once BOTH are active.
                "image": 3 * min(image, 2) + 6 * (image >= 2) + 2 * (image > 0 and volume >= 2),
                "discard": 4 * (discard >= 2 and draw > 0)
                + 4 * (discard >= 2 and energy > 0)
                + 4 * (discard >= 2 and draw > 0 and energy > 0),
                "redraw": 5 * (deck.get("Calculated Gamble+", 0) > 0 and draw + energy > 0),
            }

        # A two-card stance cycle needs net energy >= 0, an attack and repeatable draw.
        # Fear No Evil only gives Calm against an attacker. Snecko randomizes the costs.
        if "Snecko Eye" in relics:
            return {}
        lotus = int("VioletLotus" in relics)
        fast = n("Tantrum") + deck.get("Eruption+", 0)
        wrath = 1 if fast else 2 if n("Eruption") else 99
        calm = 1 if n("InnerPeace") else 2 if n("Vigilance") else 99
        unconditional = calm + wrath <= 2 + lotus
        conditional = n("FearNoEvil") > 0 and 1 + wrath <= 2 + lotus
        ready = unconditional or conditional
        rush = n("Adaptation")
        defense = n("MentalFortress") + n("TalkToTheHand")
        return {
            "draw": 5 * (rush > 0) + 2 * (rush > 1 and ready),
            "wrath": 4 * (fast > 0 and (rush > 0 or n("InnerPeace") > 0)),
            "calm": 4 * (ready and rush > 0) + 3 * (unconditional and rush > 0),
            "cycle": 6 * (ready and rush > 0 and defense > 0),
            "block": 4 * (rush > 0 and defense > 0) + 2 * (ready and n("MentalFortress") > 0),
        }

    def choose(self, obs, prior):
        """Change only legal card decisions. Leave rest, routing, keys and relics alone."""
        state = obs["scalars"]
        kind = self.kind[state[0]]
        if kind not in ("CARD_REWARD", "SHOP", "DECK_SELECT") or state[31]:
            return None
        purpose = self.purpose[state[20]] if kind == "DECK_SELECT" else "ADD"
        if purpose not in ("ADD", "REMOVE", "UPGRADE", "TRANSFORM"):
            return None
        cards = obs["cards"]
        owned = cards[cards[:, 1] == self.deck_loc]
        deck = {}
        for c in owned:
            name = self.cards[c[0]] + ("+" if c[4] else "")
            deck[name] = deck.get(name, 0) + int(c[3])
        if not deck or sum(deck.values()) != state[33]:
            return None
        relics = {self.relics[r[0]] for r in obs["relics"] if r[0]}
        active = self.evaluate(self.hero, deck, relics)
        if not active:
            return None
        if self.hero == "watcher" and state[33] > 22 and not active["draw"]:
            return None
        legal = np.flatnonzero(obs["mask"])
        if self.verbs[prior] not in ("SELECT_CARD", "SKIP", "CHOOSE_OPTION"):
            return None
        if kind == "SHOP" and self.verbs[prior] == "CHOOSE_OPTION":
            return None
        gains = {}
        for a in legal:
            if self.verbs[a] != "SELECT_CARD":
                if self.verbs[a] == "SKIP" or a == prior:
                    gains[a] = (0, "", "")
                continue
            row = cards[self.sources[a]]
            name = self.cards[row[0]]
            key = name + ("+" if row[4] else "")
            proposed = deck.copy()
            if purpose == "ADD":
                proposed[key] = proposed.get(key, 0) + 1
            else:
                if not proposed.get(key):
                    continue
                proposed[key] -= 1
                if purpose == "UPGRADE":
                    proposed[name + "+"] = proposed.get(name + "+", 0) + 1
            score = self.evaluate(self.hero, proposed, relics)
            change = {k: score[k] - active[k] for k in active}
            best = max(change, key=lambda k: abs(change[k]))
            points = sum(change.values())
            if self.hero == "watcher" and self.require_cycle:
                # Reward only a compact, energy-balanced stance engine. Do not
                # buy isolated pieces at the expense of getting through Act I.
                before = state[33] <= 16 and active["calm"] > 0
                after = sum(proposed.values()) <= 16 and score["calm"] > 0
                if not (after or (before and points < 0)):
                    points = 0
            gains[a] = (points, best, name)
        if prior not in gains or len(gains) < 2:
            return None
        chosen = max(gains, key=lambda a: (gains[a][0], a == prior))
        # Avoid costly detours for small changes and never force a speculative remove.
        delta = gains[chosen][0] - gains[prior][0]
        if delta < 4 or (gains[prior][0] < 0 and gains[chosen][0] < 0):
            return None
        reason, card = gains[chosen if gains[chosen][0] > 0 else prior][1:]
        return {
            "action": int(chosen),
            "changed": True,
            "deckPower": reason,
            "card": card,
            "prior": int(prior),
            "gain": int(delta),
        }

    @staticmethod
    def position(cards):
        # Compare visible multisets only. There is no access to future draw order.
        return tuple(
            sorted(
                (int(c[1]), int(c[0]), int(c[4]), int(c[6]), int(c[3]))
                for c in cards
                if 1 <= c[1] <= 4
            )
        )

    def hand_first(self, obs, prior):
        """Consider applying Talk to the Hand before a multi-hit Tantrum on the Heart."""
        s = obs["scalars"]
        if (
            self.hero != "watcher"
            or s[3] != 56
            or s[31]
            or self.kind[s[0]] != "COMBAT_TURN"
            or self.verbs[prior] != "PLAY"
        ):
            return None
        cards = obs["cards"]
        attack = cards[self.sources[prior]]
        if self.cards[attack[0]] != "Tantrum":
            return None
        powers = obs["powers"]
        if self.amount(powers, self.powers.index("Artifact"), owner=1):
            return None
        if s[4] + s[6] <= self.amount(powers, self.powers.index("BeatOfDeath"), owner=1):
            return None
        # Use current costs (including Confusion). Never queue the second card.
        options = []
        for action in np.flatnonzero(obs["mask"]):
            if self.verbs[action] != "PLAY":
                continue
            candidate = cards[self.sources[action]]
            if (
                self.cards[candidate[0]] == "TalkToTheHand"
                and 0 <= candidate[6] <= s[7] - attack[6]
            ):
                options.append((int(candidate[4]), -int(candidate[6]), int(action)))
        return max(options)[2] if options else None

    def combat(self, obs):
        """Credit setup in sampled outcomes, never a prediction of an infinite loop."""
        state = obs["scalars"]
        if self.hero == "silent":
            image = self.powers.index("After Image")
            beat = self.powers.index("BeatOfDeath")
            stack = self.amount(obs["powers"], image)
            cap = min(2, self.amount(obs["powers"], beat, owner=1))
            if stack >= cap or not np.any(
                (obs["cards"][:, 1] == 1) & (obs["cards"][:, 0] == self.cards.index("After Image"))
            ):
                return None

            def deployed(out, live):
                powers = out["powers"]
                gains = np.where(
                    (powers[:, :, 0] == 0) & (powers[:, :, 1] == image), powers[:, :, 2], 0
                ).sum(1)
                return np.where(live, np.maximum(0, np.minimum(gains, cap) - stack) * 0.24, 0)

            return deployed

        if state[31] or self.amount(obs["powers"], self.powers.index("Adaptation")) < 2:
            return None
        origin = self.position(obs["cards"])
        heart_hp = obs["monsters"][0, 3]

        def returned(out, live):
            s = out["scalars"]
            # A returned hand must actually damage the Heart without spending
            # HP, energy or a potion, and be ready to play again this turn.
            matched = (
                live
                & (s[:, 0] == state[0])
                & (s[:, 9] == state[9])
                & (s[:, 10] >= state[10] + 2)
                & (s[:, 61] == state[61])
                & (s[:, 7] >= state[7])
                & (s[:, 4] >= state[4])
                & (s[:, 31] == 0)
                & (out["monsters"][:, 0, 3] < heart_hp)
                & (s[:, 12:16] == state[12:16]).all(axis=1)
            )
            result = np.zeros(len(live))
            for i in np.flatnonzero(matched):
                if self.position(out["cards"][i]) == origin and np.array_equal(
                    out["potions"][i], obs["potions"]
                ):
                    result[i] = 0.55
            return result

        return returned

    @staticmethod
    def amount(powers, power, owner=0):
        return sum(int(p[2]) for p in powers if p[0] == owner and p[1] == power)
