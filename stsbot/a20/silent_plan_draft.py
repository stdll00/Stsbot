"""Opt-in Silent card choices for a known boss, before entering its room."""

from .silent_draft import PREMIUM, SilentDraft, draft
from .silent_guide import POISON


def priorities(offer):
    """Look for a missing answer, respecting the current act and public boss."""
    deck, boss, floor = offer["counts"], offer["boss"], offer["floor"]
    if not (
        (17 <= floor < 33 and boss in ("Champ", "Automaton"))
        or (34 <= floor < 50 and boss == "Time Eater")
    ):
        return

    # Keep a timed defensive play or poison burst for the turn it matters.
    multi = boss != "Automaton"
    poison = any(deck.get(name) for name in POISON)
    burst = deck.get("Catalyst") and poison
    timed = deck.get("Wraith Form v2") or burst or (multi and deck.get("PiercingWail"))
    if timed and "Runic Pyramid" not in offer["relics"]:
        yield "Well Laid Plans"

    if not deck.get("Wraith Form v2"):
        if multi and not (deck.get("PiercingWail") or deck.get("Malaise")):
            yield "Malaise"
            yield "PiercingWail"
        elif not multi:
            # Hyper Beam is one big hit. Bank block from the previous turn.
            yield "Leg Sweep"
            if deck.get("Footwork") or deck.get("Leg Sweep"):
                yield "Blur"

    if burst:
        yield "Burst"
    if deck.get("Blade Dance", 0) >= 2:
        yield "Accuracy"


def planned(offer, prior):
    """Keep the baseline pick unless a first copy fills an unmet need."""
    move = draft(offer, prior)
    choices, names = offer["choices"], offer["names"]
    if move not in choices:
        return move
    pick = names[choices.index(move)]
    if pick in PREMIUM or pick in ("Catalyst", "Noxious Fumes", "Corpse Explosion", "Footwork"):
        return move
    for name in priorities(offer):
        if name in names and not offer["counts"].get(name):
            return choices[
                max(
                    (i for i, card in enumerate(names) if card == name),
                    key=lambda i: (offer["up"][i], choices[i] == move),
                )
            ]
    return move


class PlanDraft(SilentDraft):
    def choose(self, obs, prior):
        if obs["scalars"][self.kind] != self.reward:
            return prior
        offer = self.view.describe({k: v[None] for k, v in obs.items()}, 0)
        return planned(offer, prior) if offer else prior
