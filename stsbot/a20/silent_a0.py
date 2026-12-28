"""A0 Silent card rewards. Rate the whole offer, including the option to skip."""

from .silent_draft import DAMAGE, SilentDraft
from .silent_guide import POISON

# Ordinal priorities. An upgrade adds two points, so a close decision depends
# on the actual version on offer.
BASE = {
    "Apotheosis": 19,
    "After Image": 18,
    "Footwork": 18,
    "Noxious Fumes": 18,
    "Leg Sweep": 15,
    "Malaise": 15,
    "Backflip": 14,
    "Dodge and Roll": 13,
    "Adrenaline": 13,
    "Master of Strategy": 13,
    "Blur": 12,
    "Wraith Form v2": 11,
    "Dark Shackles": 11,
    "Dash": 11,
    "Deflect": 10,
    "Cloak And Dagger": 10,
    "Crippling Poison": 8,
    "Bouncing Flask": 8,
    "Deadly Poison": 7,
    "Escape Plan": 5,
}
# Only while short of non-starter damage. Later on these small attacks
# compete with block and poison for draws.
OPENING = {
    "Noxious Fumes": 19,
    "Corpse Explosion": 16,
    "Dash": 16,
    "Bouncing Flask": 15,
    "Crippling Poison": 15,
    "Deadly Poison": 14,
    "Glass Knife": 12,
    "Die Die Die": 12,
    "Blade Dance": 11,
    "Dagger Spray": 11,
    "Predator": 11,
    "Cloak And Dagger": 11,
    "Backstab": 10,
    "Poisoned Stab": 9,
    "Terror": 8,
    "All Out Attack": 8,
    "Flying Knee": 7,
    "Quick Slash": 7,
    "Sucker Punch": 7,
    "Skewer": 7,
    "Masterful Stab": 7,
    "Dagger Throw": 6,
    "Bane": 6,
    "Slice": 6,
}


def pick_reward(offer, prior):
    if prior not in offer["choices"]:
        return prior  # Preserve non-card rewards such as Singing Bowl.
    deck = offer["counts"]
    early = offer["floor"] < 16 and sum(deck.get(c, 0) for c in DAMAGE) < 3
    poison = sum(deck.get(c, 0) for c in POISON)
    shivs = deck.get("Blade Dance", 0) + deck.get("Cloak And Dagger", 0)
    scores = BASE.copy()
    scores[""] = 4 if early else 7
    scores["Blade Dance"] = 7 if shivs else 11
    scores["PiercingWail"] = 9 if deck.get("PiercingWail", 0) < 2 else 4
    scores["Corpse Explosion"] = 4 if deck.get("Corpse Explosion") else 12
    scores["Catalyst"] = 16 if poison else 11
    if deck.get("Catalyst"):
        scores["Burst"] = 8
        if poison < 2:
            scores.update({"Bouncing Flask": 13, "Deadly Poison": 12, "Crippling Poison": 11})
    elif poison >= 3:
        scores.update({"Bouncing Flask": 4, "Deadly Poison": 3, "Crippling Poison": 5})
    if shivs >= 2:
        scores.update(
            {"Accuracy": 11, "Infinite Blades": 7, "Envenom": 10, "A Thousand Cuts": 9, "Terror": 9}
        )
    if early:
        scores.update(OPENING)

    def rank(option):
        move, name, upgraded = option
        return scores.get(name, 0) + 2 * upgraded, move == prior

    options = zip(offer["choices"], offer["names"], offer["up"], strict=True)
    return max(options, key=rank)[0]


class SilentA0Draft(SilentDraft):
    def __init__(self, schema, *, policy=None, progress=None):
        super().__init__(schema)
        self.policy = policy
        self.progress = progress

    def choose(self, obs, prior):
        if obs["scalars"][self.kind] != self.reward:
            return prior
        offer = self.view.describe({k: v[None] for k, v in obs.items()}, 0)
        if not offer:
            return prior
        move = pick_reward(offer, prior)
        if self.policy is None or offer["floor"] in (16, 33):
            return move
        from .silent_credit import recommend

        move = recommend(offer, move, self.policy)[0]
        # The second model was trained on parents already using the first.
        if self.progress is not None and offer["act"] <= 3 and offer["floor"] != 50:
            move = recommend(offer, move, self.progress)[0]
        return move
