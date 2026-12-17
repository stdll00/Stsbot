"""Silent combat and drafting priorities for the public-observation search policy."""

import numpy as np

from .tactics import CARDS, RELICS, SOURCE, VERB
from .turn import TurnSearch

# Value the effects that remain after this turn, including passive damage and block.
PLAYER = {
    "Strength": 5,
    "Dexterity": 12,
    "Noxious Fumes": 15,
    "Thorns": 4,
    "After Image": 16,
    "Envenom": 16,
    "Accuracy": 3,
    "Infinite Blades": 10,
    "Thousand Cuts": 16,
    "Tools Of The Trade": 7,
    "IntangiblePlayer": 6,
    "Next Turn Block": 0.75,
    "Draw": 4,
    "Energized": 5,
}
ENEMY = {
    "Strength": -4,
    "Poison": 2.7,
    "Vulnerable": 3,
    "Weakened": 3,
    "CorpseExplosionPower": 10,
}


class SilentSearch(TurnSearch):
    def __init__(self, games):
        super().__init__(games)
        self.weights = np.zeros((2, len(self.powers) + 1))
        for owner, effects in enumerate((PLAYER, ENEMY)):
            for name, value in effects.items():
                self.weights[owner, self.powers[name]] = value

        # Intangible can cover several turns of poison ticks. Losing Dexterity
        # in the process matters less when those attacks hit for one.
        self.ascent_weights = self.weights.copy()
        for name, value in {
            "IntangiblePlayer": 29,
            "Dexterity": 5,
            "Noxious Fumes": 13,
            "After Image": 21,
            "Night Terror": 7,
            "Tools Of The Trade": 8,
            "Burst": 5,
        }.items():
            self.ascent_weights[0, self.powers[name]] = value
        self.ascent_weights[1, self.powers["Strength"]] = -2.5
        self.ascent_weights[1, self.powers["Vulnerable"]] = 0.9

    def _potential(self, out):
        powers = out["powers"]
        # Cap long-duration effects (e.g. Terror) to avoid drowning out actual HP loss.
        weights = self.ascent_weights if self.ascent else self.weights
        weight = weights[(powers[:, :, 0] != 0).astype(int), powers[:, :, 1]]
        # Retain an incentive to multiply poison with Catalyst on high-HP bosses.
        cap = np.where(powers[:, :, 1] == self.powers["Poison"], 100, 10) if self.ascent else 20
        value = (weight * np.minimum(powers[:, :, 2], cap)).sum(1)
        state = out["scalars"]
        if not self.ascent:
            if self.adaptive:
                # A lone Mad Gremlin gains 2 Strength on hit. At -4 per stack
                # even a free 6-damage Strike loses points, so we can block
                # forever. Halve that cost once there is no other target.
                enemy = powers[:, :, 0] == 1
                angry = (enemy & (powers[:, :, 1] == self.powers["Angry"])).any(1)
                alone = out["monsters"][:, 1, 0] == 0
                if (alone & angry).any():
                    strength = enemy & (powers[:, :, 1] == self.powers["Strength"])
                    stacks = (strength * powers[:, :, 2]).sum(1).clip(0, cap)
                    value += (alone & angry) * stacks * (-0.5 * ENEMY["Strength"])
            return value + 0.05 * state[:, self.s["hp"]]
        # The Heart caps damage per turn. Preserve HP and Intangible while
        # building up poison to keep damaging it during its multi-attacks.
        heart = (state[:, self.s["act"]] == 4) & (state[:, self.s["room_kind"]] == self.boss)
        return (value + state[:, self.s["hp"]]) * np.where(heart, 2.5, 1.0)


DRAFT = (
    "Noxious Fumes",
    "Corpse Explosion",
    "Bouncing Flask",
    "Crippling Poison",
    "Adrenaline",
    "Footwork",
    "Catalyst",
    "After Image",
    "Deadly Poison",
    "Poisoned Stab",
    "Dash",
    "Blade Dance",
    "Leg Sweep",
    "Glass Knife",
    "Malaise",
    "Dagger Spray",
    "Die Die Die",
    "Terror",
    "PiercingWail",
    "Predator",
    "Caltrops",
    "A Thousand Cuts",
    "Backstab",
    "Dagger Throw",
    "All Out Attack",
    "Masterful Stab",
    "Backflip",
    "Cloak And Dagger",
    "Escape Plan",
)
AREA = ("Corpse Explosion", "Crippling Poison", "Dagger Spray", "Die Die Die", "All Out Attack")
POISON = (
    "Poisoned Stab",
    "Crippling Poison",
    "Deadly Poison",
    "Corpse Explosion",
    "Bouncing Flask",
    "Noxious Fumes",
)
UPGRADE = (
    "Noxious Fumes",
    "Catalyst",
    "Crippling Poison",
    "Footwork",
    "Bouncing Flask",
    "Neutralize",
    "Dagger Spray",
    "Glass Knife",
    "Deadly Poison",
    "Leg Sweep",
    "Blade Dance",
)
BOSS = (
    "Fusion Hammer",
    "Cursed Key",
    "Sozu",
    "Ectoplasm",
    "SlaversCollar",
    "Velvet Choker",
    "Calling Bell",
    "Pandora's Box",
)


REMOVE = (
    "Regret",
    "Pain",
    "Doubt",
    "Normality",
    "Clumsy",
    "Injury",
    "Decay",
    "Shame",
    "Parasite",
    "Grand Finale",
    "Setup",
    "Doppelganger",
    "Finisher",
    "Eviscerate",
    "Riddle With Holes",
    "Choke",
    "Storm of Steel",
    "Reflex",
    "Outmaneuver",
    "Concentrate",
    "Tactician",
    "Infinite Blades",
    "Strike_G",
    "Defend_G",
)


def draft_order(deck):
    """Cover groups early and require the relevant enabler for Catalyst or Accuracy."""
    order = list(DRAFT)
    if deck.isdisjoint(AREA):
        order[1:1] = AREA
    if deck.isdisjoint(POISON):
        order.remove("Catalyst")
    if "Blade Dance" in deck:
        order.insert(4, "Accuracy")
    return order


def poison_order(deck):
    """Keep the rotation small once the deck can apply poison."""
    order = ["Wraith Form v2", "Catalyst", "Adrenaline", "Apotheosis", "Burst", "After Image"]
    if deck.isdisjoint(("Noxious Fumes", "Corpse Explosion")):
        order += ["Noxious Fumes", "Corpse Explosion"]
    if deck.isdisjoint(("Crippling Poison", "Corpse Explosion", "Bouncing Flask")):
        order += ["Crippling Poison", "Bouncing Flask"]
    order += ["PiercingWail", "Leg Sweep", "Malaise", "Backflip", "Escape Plan"]
    return order


def route(rules, obs, i, kind, state, fallback):
    """Route around forced Act 1 elites, then spend on long-fight damage sources."""
    s = rules.s
    legal = np.flatnonzero(obs["mask"][i])
    if kind == "MAP" and state[s["act"]] == 1:
        options = [a for a in legal if VERB[a] == "CHOOSE_OPTION"]

        def score(a):
            path = obs["paths"][i, SOURCE[a] + 1]

            def value(name):
                return int(path[rules.schema.col("paths", name)])

            room = rules.schema.enums["room_symbol"][value("symbol")]
            immediate = {
                "REST": 2,
                "SHOP": 2 if state[s["gold"]] >= 100 else -1,
                "MONSTER": 1 if state[s["floor"]] < 5 else 0,
                "ELITE": -12,
                "EMERALD": -12,
            }.get(room, 0)
            return (
                immediate
                + 1.8 * value("end_rest_max")
                - 12 * value("end_elite_min")
                + 0.3 * value("end_monster_max")
            )

        return max(options, key=score, default=fallback)
    if kind in ("SHOP", "CARD_REWARD", "DECK_SELECT"):
        cards = obs["cards"][i]
        offers = {CARDS[cards[SOURCE[a], 0]]: a for a in legal if VERB[a] == "SELECT_CARD"}
        if kind == "DECK_SELECT":
            if rules.ascent and state[s["select_purpose"]] == rules.schema.code(
                "select_purpose", "REMOVE"
            ):
                return next((offers[k] for k in REMOVE if k in offers), fallback)
            if state[s["select_purpose"]] != rules.schema.code("select_purpose", "UPGRADE"):
                return fallback
            order = UPGRADE + DRAFT
            if rules.ascent:
                order = (
                    "Wraith Form v2",
                    "Catalyst",
                    "Burst",
                    "Noxious Fumes",
                    "Crippling Poison",
                    *order,
                )
        else:
            deck_slot = rules.schema.code("loc", "DECK")
            deck = {CARDS[c[0]] for c in cards if c[1] == deck_slot}
            if rules.ascent and not deck.isdisjoint(POISON):
                order = poison_order(deck)
                skip = next((a for a in legal if VERB[a] == "SKIP"), fallback)
                if kind == "SHOP":
                    purge = rules.schema.code("option_kind", "SHOP_PURGE")
                    skip = next(
                        (
                            a
                            for a in legal
                            if VERB[a] == "CHOOSE_OPTION"
                            and obs["options"][i, SOURCE[a], 0] == purge
                        ),
                        skip,
                    )
                return next((offers[k] for k in order if k in offers), skip)
            order = draft_order(deck)
            if kind == "SHOP":
                order = order[:15]
            elif state[s["floor"]] >= 4:
                fallback = next((a for a in legal if VERB[a] == "SKIP"), fallback)
        return next((offers[k] for k in order if k in offers), fallback)
    if kind == "BOSS_RELIC":
        relics = {
            RELICS[obs["options"][i, SOURCE[a], 1]]: a for a in legal if VERB[a] == "CHOOSE_OPTION"
        }
        return next((relics[k] for k in BOSS if k in relics), fallback)
    if (
        kind == "CAMPFIRE"
        and state[s["floor"]] in (15, 32)
        and state[s["hp"]] < 0.8 * state[s["max_hp"]]
    ):
        return next(
            (
                a
                for a in legal
                if VERB[a] == "CHOOSE_OPTION"
                and rules.camp[obs["options"][i, SOURCE[a], 1]] == "RestOption"
            ),
            fallback,
        )
    return fallback
