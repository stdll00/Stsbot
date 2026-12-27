"""Optional Silent draft. Secure early damage, then make room for scaling and defense."""

from .build import FAMILIES
from .silent_credit import RewardView
from .silent_guide import DISCARD, POISON

# Count actual damage cards added to the starting deck. Shivs are skills.
DAMAGE = (set(FAMILIES["attack"]) - {"Terror", "Strike_G"}) | {
    "Blade Dance",
    "Deadly Poison",
    "Bouncing Flask",
    "Noxious Fumes",
    "Corpse Explosion",
}
FILLER = {
    "Flying Knee",
    "Heel Hook",
    "Sucker Punch",
    "Quick Slash",
    "Bane",
    "Slice",
    "Masterful Stab",
    "Outmaneuver",
    "Poisoned Stab",
    "Choke",
    "Endless Agony",
    "Underhanded Strike",
    "All Out Attack",
    "Riddle With Holes",
    "Skewer",
    "Unload",
    "Infinite Blades",
    "Flechettes",
    "Distraction",
    "Grand Finale",
    "Setup",
}
PREMIUM = {"Apotheosis", "Wraith Form v2", "After Image", "Adrenaline"}


def draft(offer, prior):
    """Return a legal card or skip. Preserve other choices, including Singing Bowl."""
    choices = offer["choices"]
    if prior not in choices:
        return prior
    held = offer["counts"]
    old = offer["names"][choices.index(prior)]
    if old in PREMIUM:
        return prior

    def count(group):
        return sum(held.get(name, 0) for name in group)

    early = offer["floor"] < 16 and count(DAMAGE) < 3
    poison = count(POISON)
    discard = count(DISCARD)
    picks = {name: 10 for name in PREMIUM}
    if early:
        picks.update(
            dict.fromkeys(
                (
                    "Glass Knife",
                    "Dash",
                    "Blade Dance",
                    "Dagger Spray",
                    "Backstab",
                    "Dagger Throw",
                    "Predator",
                ),
                7,
            )
        )
    if not held.get("Corpse Explosion"):
        picks["Corpse Explosion"] = 8
    if poison:
        picks["Catalyst"] = 9
    if not held.get("Noxious Fumes"):
        picks["Noxious Fumes"] = 8
    if held.get("Catalyst") and poison < 2:
        picks.update(dict.fromkeys(("Bouncing Flask", "Deadly Poison", "Crippling Poison"), 8))
    if held.get("Footwork", 0) < 2:
        picks["Footwork"] = 7
    if not early:
        # Favor repeatable defense and cycling rather than additional one-shot hits.
        for name in ("Leg Sweep", "PiercingWail", "Backflip"):
            if held.get(name, 0) < 2:
                picks[name] = 6 if name not in held else 4
        if not held.get("Terror"):
            picks["Terror"] = 5
        if not held.get("Well Laid Plans") and "Runic Pyramid" not in offer["relics"]:
            picks["Well Laid Plans"] = 4
        if held.get("Acrobatics", 0) < 1 + int(offer["energy_master"] >= 4):
            picks["Acrobatics"] = 4
        if discard >= 2:
            for name in ("Reflex", "Tactician"):
                if name not in held:
                    picks[name] = 4
        if held.get("Footwork"):
            picks.update(dict.fromkeys(("Dodge and Roll", "Deflect", "Blur"), 4))
        if count(("After Image", "Envenom", "Accuracy")):
            picks.update(dict.fromkeys(("Blade Dance", "Cloak And Dagger"), 6))
        if old in FILLER or (old in ("Tactician", "Reflex") and discard < 2):
            picks[""] = 2
    scores = [
        (picks.get(name, 0), upgraded, move == prior)
        for name, upgraded, move in zip(offer["names"], offer["up"], choices, strict=True)
    ]
    best = max(range(len(choices)), key=scores.__getitem__)
    return choices[best] if scores[best][0] else prior


class SilentDraft:
    def __init__(self, schema):
        self.view = RewardView(schema)
        self.kind = self.view.s["decision_kind"]
        self.reward = self.view.reward

    def choose(self, obs, prior):
        if obs["scalars"][self.kind] != self.reward:
            return prior
        offer = self.view.describe({k: v[None] for k, v in obs.items()}, 0)
        return draft(offer, prior) if offer else prior
