"""Optional Silent reward overlay for early survival and sustained boss damage."""

from .silent_draft import DAMAGE, PREMIUM, SilentDraft, draft
from .silent_guide import POISON


def scaling(offer, prior):
    choices, names = offer["choices"], offer["names"]
    if prior not in choices:
        return prior
    move = draft(offer, prior)
    pick = names[choices.index(move)]
    if pick in PREMIUM:
        return move
    deck = offer["counts"]
    floor = offer["floor"]
    poison = sum(deck.get(card, 0) for card in POISON)
    attacks = sum(deck.get(card, 0) for card in DAMAGE)
    shivs = deck.get("Blade Dance", 0) + deck.get("Cloak And Dagger", 0)
    time_eater = floor >= 34 and offer["boss"] == "Time Eater"
    # Before fighting the first burning elite keep the original damage pick.
    if floor < 16 and attacks < 3:
        if names[choices.index(prior)] in DAMAGE and pick not in DAMAGE:
            return prior
        return move

    priorities = []
    if poison:
        priorities.append("Catalyst")
    if deck.get("Catalyst"):
        if poison < 2:
            priorities.extend(("Bouncing Flask", "Deadly Poison", "Crippling Poison"))
        priorities.append("Burst")
    if not deck.get("Noxious Fumes"):
        priorities.append("Noxious Fumes")
    if not deck.get("Malaise"):
        priorities.append("Malaise")
    if not deck.get("Corpse Explosion"):
        priorities.append("Corpse Explosion")
    if shivs >= 2 and not deck.get("Accuracy"):
        priorities.append("Accuracy")
    if time_eater:
        priorities.extend(("Leg Sweep", "Crippling Poison", "Deadly Poison"))
    for name in priorities:
        if name in names:
            return choices[
                max(
                    (i for i, n in enumerate(names) if n == name),
                    key=lambda i: (offer["up"][i], choices[i] == move),
                )
            ]

    if floor >= 17:
        # A large deck cycles slowly. Limit redundant attacks unless shivs fuel powers.
        shiv_engine = any(deck.get(n) for n in ("After Image", "Envenom", "Accuracy"))
        if (
            pick in ("Blade Dance", "Cloak And Dagger")
            and not shiv_engine
            and (shivs >= 2 or time_eater)
        ):
            return choices[names.index("")]
        if pick in ("Dagger Throw", "Dagger Spray", "Caltrops", "Prepared") and deck.get(pick):
            return choices[names.index("")]
    return move


class SilentScaling(SilentDraft):
    def choose(self, obs, prior):
        if obs["scalars"][self.kind] != self.reward:
            return prior
        offer = self.view.describe({k: v[None] for k, v in obs.items()}, 0)
        return scaling(offer, prior) if offer else prior
