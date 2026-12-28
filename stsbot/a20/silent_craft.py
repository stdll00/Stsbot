"""Optional Silent shop and permanent deck edits on visible, legal choices."""

from collections import Counter

import numpy as np

from .silent_assist import CURSES
from .silent_guide import POISON
from .silent_potions import POTIONS
from .tactics import CARDS, RELICS, SOURCE, VERB

CORE = ("Apotheosis", "Wraith Form v2", "Footwork", "After Image", "Adrenaline")
BASIC = ("Strike_G", "Defend_G")
SCALING = ("After Image", "Footwork", "Noxious Fumes", "Adrenaline", "Malaise")
SUPPLIES = (
    "Incense Burner",
    "TungstenRod",
    "Bronze Scales",
    "Torii",
    "Lizard Tail",
    "FossilizedHelix",
    "Kunai",
    "Shuriken",
    "Oddly Smooth Stone",
    "FairyPotion",
    "CultistPotion",
    "LiquidBronze",
    "GhostInAJar",
    "Dexterity Potion",
    "PowerPotion",
)


class SilentCraft:
    kinds = ("SHOP", "DECK_SELECT")

    def __init__(self, schema, *, early_veto=(), lean=False, stock_up=False):
        self.lean = lean
        self.stock_up = stock_up
        self.early_veto = frozenset(early_veto)
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.shop, self.select = (schema.code("decision_kind", k) for k in self.kinds)
        self.purpose = schema.enums["select_purpose"]
        self.deck = schema.code("loc", "DECK")
        self.purge = schema.code("option_kind", "SHOP_PURGE")
        self.relic = schema.code("option_kind", "SHOP_RELIC")
        self.potion = schema.code("option_kind", "SHOP_POTION")

    def supplies(self, floor, cards, by_name, options):
        # The engine groups identical deck cards. In wave2 the five scaling
        # cards stay eligible for repeats until both versions are present.
        # A hard two-copy limit was tested separately on training runs.
        versions = Counter(CARDS[c[0]] for c in cards if c[1] == self.deck)
        for card in (
            "Apotheosis",
            *SCALING,
            "Caltrops",
            "Leg Sweep",
            "Catalyst",
            "Corpse Explosion",
        ):
            if card == "Catalyst" and not versions.keys() & POISON:
                continue
            if card in by_name and versions[card] < (2 if card in SCALING else 1):
                return by_name[card]
        if floor >= 17:
            items = {}
            for move, option in options.items():
                if option[0] == self.relic:
                    items[RELICS[option[1]]] = move
                elif option[0] == self.potion:
                    items[POTIONS[option[1]]] = move
            return next((items[name] for name in SUPPLIES if name in items), None)
        return None

    def choose(self, obs, prior):
        move = self.propose(obs, prior)
        state = obs["scalars"]
        if (
            self.early_veto
            and move != prior
            and state[self.s["decision_kind"]] == self.shop
            and state[self.s["floor"]] < 17
        ):
            if VERB[move] == "SELECT_CARD":
                name = CARDS[obs["cards"][SOURCE[move], 0]]
            elif VERB[move] == "CHOOSE_OPTION" and obs["options"][SOURCE[move], 0] == self.purge:
                name = "SHOP_PURGE"
            else:
                return move
            if name in self.early_veto:
                return prior
        return move

    def propose(self, obs, prior):
        state = obs["scalars"]
        kind = state[self.s["decision_kind"]]
        floor = state[self.s["floor"]]
        if (floor >= 50 and not self.lean) or state[self.s["obs_overflow"]]:
            return prior
        if kind == self.shop:
            if VERB[prior] not in ("SELECT_CARD", "CHOOSE_OPTION", "SKIP"):
                return prior
        elif kind == self.select:
            if VERB[prior] != "SELECT_CARD":
                return prior
        else:
            return prior
        cards = obs["cards"]
        moves = np.flatnonzero(obs["mask"])
        choices = {int(a): cards[SOURCE[a]] for a in moves if VERB[a] == "SELECT_CARD"}
        by_name = {CARDS[c[0]]: a for a, c in choices.items()}
        if kind == self.shop:
            options = {
                int(a): obs["options"][SOURCE[a]] for a in moves if VERB[a] == "CHOOSE_OPTION"
            }
            if self.stock_up and floor >= 1:
                buy = self.supplies(floor, cards, by_name, options)
                if buy is not None:
                    return buy
            purge = next((a for a, c in options.items() if c[0] == self.purge), None)
            held = {CARDS[c[0]] for c in cards if c[1] == self.deck}
            if purge is not None and held.intersection(CURSES[:3]):
                return purge
            picks = CORE + (("Catalyst",) if held.intersection(POISON) else ())
            for name in picks + ("Noxious Fumes", "Corpse Explosion", "Leg Sweep"):
                if name in by_name and (
                    name in ("Wraith Form v2", "Adrenaline") or name not in held
                ):
                    return by_name[name]
            if purge is not None and held.intersection(CURSES):
                return purge
            if self.lean and floor > 5:
                # Once past the first few fights, spend spare gold thinning
                # the deck before buying marginal attacks or consumables.
                if purge is not None and "Strike_G" in held:
                    return purge
                if prior in choices:
                    return next((int(a) for a in moves if VERB[a] == "SKIP"), prior)
            if prior in options and options[prior][0] == self.relic:
                return prior
            if prior in choices and CARDS[choices[prior][0]] in (
                "Blade Dance",
                "PiercingWail",
                "Backflip",
            ):
                return prior
            if purge is not None and floor >= 17 and "Strike_G" in held and prior in choices:
                return purge
            return prior
        purpose = self.purpose[state[self.s["select_purpose"]]]
        old = CARDS[choices[prior][0]]
        if purpose in ("REMOVE", "TRANSFORM"):
            if purpose == "REMOVE":
                for name in CURSES:
                    if name in by_name:
                        return by_name[name]
            if old in BASIC and not choices[prior][4]:
                return prior
            for name in BASIC:
                for a, c in choices.items():
                    if CARDS[c[0]] == name and not c[4]:
                        return a
        if purpose == "DUPLICATE" and (old in CURSES or old in BASIC):
            for name in CORE + ("Noxious Fumes", "Blade Dance", "Backflip"):
                if name in by_name:
                    return by_name[name]
            return next((a for name, a in by_name.items() if name not in CURSES), prior)
        if purpose == "UPGRADE" and old not in ("Apotheosis", "Wraith Form v2", "Catalyst"):
            for name in ("Apotheosis", "Wraith Form v2", "Footwork", "Noxious Fumes"):
                if name in by_name:
                    return by_name[name]
        return prior
