"""Public deck information for Silent reward choices, shared with offline fitting."""

from collections import Counter

from sts_env import vocab_names

from .tactics import CARDS, RELICS

BOSSES = ("", *vocab_names()["encounter"])


class DeckView:
    def __init__(self, schema):
        self.deck = schema.code("loc", "DECK")
        self.count = schema.col("cards", "count")
        self.up = schema.col("cards", "upgrades")
        self.boss = schema.col("scalars", "act_boss_id")

    def describe(self, obs, i):
        cards = obs["cards"][i]
        counts = Counter()
        upgraded = 0
        for c in cards[cards[:, 1] == self.deck]:
            n = int(c[self.count])
            counts[CARDS[c[0]]] += n
            if c[self.up]:
                upgraded += n
        return {
            "counts": dict(counts),
            "upgraded": upgraded,
            "boss": BOSSES[obs["scalars"][i, self.boss]],
            "relics": sorted(RELICS[r[0]] for r in obs["relics"][i] if r[0]),
        }


# Membership shares statistical strength between similar offers. No fixed card
# rankings or bonuses: the paired rollouts learn all signs and magnitudes.
FAMILIES = {
    "poison": (
        "Noxious Fumes",
        "Bouncing Flask",
        "Crippling Poison",
        "Deadly Poison",
        "Poisoned Stab",
        "Corpse Explosion",
        "Envenom",
    ),
    "shiv": ("Blade Dance", "Infinite Blades", "Cloak And Dagger", "Storm of Steel"),
    "discard": (
        "Dagger Throw",
        "Acrobatics",
        "Prepared",
        "Calculated Gamble",
        "Survivor",
        "Storm of Steel",
        "Tools of the Trade",
        "Concentrate",
        "Unload",
        "All Out Attack",
    ),
    "draw": (
        "Acrobatics",
        "Quick Slash",
        "Backflip",
        "Calculated Gamble",
        "Escape Plan",
        "Adrenaline",
        "Expertise",
        "Dagger Throw",
        "Predator",
        "Prepared",
        "Reflex",
        "Tools of the Trade",
    ),
    "block": (
        "Backflip",
        "Deflect",
        "Blur",
        "Dodge and Roll",
        "Dash",
        "Leg Sweep",
        "Cloak And Dagger",
        "Defend_G",
        "Survivor",
        "Escape Plan",
    ),
    "mitigate": (
        "Wraith Form v2",
        "PiercingWail",
        "Malaise",
        "Crippling Poison",
        "Leg Sweep",
        "Sucker Punch",
        "Neutralize",
        "Dark Shackles",
    ),
    "area": (
        "All Out Attack",
        "Dagger Spray",
        "Die Die Die",
        "Noxious Fumes",
        "Crippling Poison",
        "Corpse Explosion",
        "A Thousand Cuts",
    ),
    "power": (
        "Footwork",
        "Caltrops",
        "Accuracy",
        "After Image",
        "Tools of the Trade",
        "A Thousand Cuts",
        "Noxious Fumes",
        "Envenom",
        "Well Laid Plans",
        "Wraith Form v2",
        "Infinite Blades",
    ),
    "energy": (
        "Tactician",
        "Adrenaline",
        "Concentrate",
        "Flying Knee",
        "Outmaneuver",
        "Bullet Time",
        "Doppelganger",
    ),
    "multi": (
        "Riddle With Holes",
        "Dagger Spray",
        "Blade Dance",
        "Glass Knife",
        "Endless Agony",
        "Skewer",
        "Eviscerate",
        "Finisher",
        "Cloak And Dagger",
        "Infinite Blades",
    ),
    "attack": (
        "Dash",
        "Glass Knife",
        "Eviscerate",
        "Flying Knee",
        "Skewer",
        "Backstab",
        "Poisoned Stab",
        "Bane",
        "Slice",
        "Dagger Throw",
        "Strike_G",
        "Predator",
        "Riddle With Holes",
        "All Out Attack",
        "Die Die Die",
        "Dagger Spray",
        "Sucker Punch",
        "Quick Slash",
        "Underhanded Strike",
        "Endless Agony",
        "Choke",
        "Terror",
        "Heel Hook",
        "Finisher",
        "Masterful Stab",
        "Unload",
        "Flechettes",
    ),
    "costly": (
        "Wraith Form v2",
        "Dash",
        "Riddle With Holes",
        "Leg Sweep",
        "Bouncing Flask",
        "Corpse Explosion",
        "A Thousand Cuts",
        "Predator",
        "Choke",
        "Eviscerate",
        "Bullet Time",
        "Crippling Poison",
        "Night Terror",
        "Underhanded Strike",
    ),
    "free": (
        "Adrenaline",
        "Escape Plan",
        "Backstab",
        "Calculated Gamble",
        "Deflect",
        "Endless Agony",
        "Masterful Stab",
        "Prepared",
        "Slice",
        "Neutralize",
        "Concentrate",
        "Grand Finale",
    ),
}


def context(r):
    counts = r["counts"]
    size = max(1, r["deck_size"])
    share = 24 / size
    groups = {}
    for k, names in FAMILIES.items():
        divisor = 4 if k in ("block", "attack") else 2
        groups[k] = min(2.0, share * sum(counts.get(n, 0) for n in names) / divisor)
    return {
        **groups,
        "energy_master": r["energy_master"] - 4,
        "size": (size - 28) / 12,
        "basic": share * (counts.get("Strike_G", 0) + counts.get("Defend_G", 0)) / 6,
        "up": r["upgraded"] / size,
        "late": (r["floor"] - 41) / 8,
        "health": r["hp"] / max(1, r["max_hp"]) - 0.5,
        r["boss"]: 1.0,
    }


def features(row, name, upgraded, state):
    counts = row["counts"]
    relics = set(row["relics"])
    if not name:
        return {
            "skip": 1.0,
            "bowl": float("Singing Bowl" in relics),
            **{"skip/" + k: v for k, v in state.items()},
        }
    family = {k for k, names in FAMILIES.items() if name in names}
    result = {
        name: 1.0,
        "upgrade": float(upgraded),
        "duplicates": float(min(2, counts.get(name, 0))),
        name + "/up": 0.5 * upgraded,
        name + "/energy": 0.3 * state["energy_master"],
    }
    for group in sorted(family):
        result["@" + group] = 0.5
        for k, v in state.items():
            result[group + "/" + k] = 0.23 * v
    # Bidirectional interactions pool rare cards with their enablers.
    for tag, group, cards, items in (
        ("toxin", "poison", ("Catalyst", "Bane"), ("Snake Skull", "TwistedFunnel", "The Specimen")),
        (
            "knife",
            "shiv",
            ("Accuracy", "After Image", "Envenom", "A Thousand Cuts"),
            ("WristBlade", "Dead Branch"),
        ),
        ("hits", "multi", ("Envenom", "Finisher"), ("Shuriken", "Kunai", "Ornamental Fan")),
        ("dex", "block", ("Footwork",), ("Oddly Smooth Stone", "Kunai")),
        (
            "cycling",
            "discard",
            ("Reflex", "Tactician", "Eviscerate", "Underhanded Strike"),
            ("Tingsha", "Tough Bandages", "HoveringKite", "Runic Pyramid"),
        ),
    ):
        if name in cards:
            result["has/" + tag] = state[group]
        if group in family:
            result["enables/" + tag] = float(any(c in counts for c in cards))
            result["relic/" + tag] = float(not relics.isdisjoint(items))
    return result


def design(r):
    state = context(r)
    return [features(r, n, u, state) for n, u in zip(r["names"], r["up"], strict=True)]


def strength(r):
    """Features for a separate estimate of reaching 51 from the current deck."""
    state = context(r)
    return {
        **state,
        "bias": 1.0,
        "hp": r["hp"] / 60,
        "max_hp": r["max_hp"] / 60,
        "hp_late": state["late"] * state["health"],
        "ruby": float(r["ruby_key"]),
        **{"card/" + name: min(3, n) for name, n in r["counts"].items()},
        **{"relic/" + name: 0.6 for name in r["relics"]},
    }


def preserve(r, guard):
    w = guard["weights"]
    return sum(w.get(k, 0.0) * v for k, v in strength(r).items()) >= guard["threshold"]
