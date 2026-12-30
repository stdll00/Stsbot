"""Two alternatives at a public Silent card offer. No RNG or future observations."""

from .silent_a0 import pick_reward
from .silent_draft import DAMAGE
from .silent_guide import POISON


def alternative(offer, prior):
    """Compare a take with a skip. Preserve non-card moves such as Singing Bowl."""
    if not offer or prior not in offer["choices"] or offer["names"].count("") != 1:
        return None
    skip = offer["names"].index("")
    if len(offer["choices"]) < 2:
        return None
    if offer["choices"][skip] != prior:
        return offer["choices"][skip]
    # Apply the existing deck-aware tie breaker over just the non-skip cards.
    cards = offer.copy()
    for key in ("choices", "names", "up"):
        cards[key] = [x for i, x in enumerate(offer[key]) if i != skip]
    return pick_reward(cards, cards["choices"][0])


def context(offer, prior, other):
    """A take/skip contrast, stratified only by information visible at this offer."""
    deck = offer["counts"]
    taking = bool(offer["names"][offer["choices"].index(prior)])
    index = offer["choices"].index(prior if taking else other)
    card = offer["names"][index]
    act = offer["act"]
    if offer["floor"] in (16, 33):
        phase = f"boss{act}"
    elif act == 1 and sum(n for c, n in deck.items() if c in DAMAGE) < 3:
        phase = "opening"
    else:
        phase = f"act{act}"
    # Learn the sign of each interaction, including whether extra copies help.
    poison = any(c in deck for c in POISON)
    shiv = "Blade Dance" in deck or "Cloak And Dagger" in deck
    return card, phase, int(taking), offer["up"][index], int(card in deck), int(poison), int(shiv)


def features(key):
    """Share evidence across decks while allowing a different effect for each card."""
    card, phase, taking, up, owned, poison, shiv = key
    values = {card: 1.0, "phase/" + phase: 1.0, phase + "/" + card: 1.0}
    for name, flag in (
        ("prior", taking),
        ("upgrade", up),
        ("owned", owned),
        ("poison", poison),
        ("shiv", shiv),
    ):
        if flag:
            values["all/" + name] = 1.0
            values[card + "/" + name] = 0.5
    return values


def group(key):
    return "/".join(map(str, key[:3]))


def gain(key, policy):
    """Weights predict take minus skip. Return the gain from changing the prior."""
    if policy["support"].get(group(key), 0) < policy["minimum"]:
        return 0.0
    delta = sum(policy["weights"].get(k, 0.0) * v for k, v in features(key).items())
    return -delta if key[2] else delta


def recommend(offer, prior, policy):
    """Change the prior only within the trained pair and with enough evidence."""
    other = alternative(offer, prior)
    if other is None:
        return prior
    improvement = gain(context(offer, prior, other), policy)
    return other if improvement > policy["margin"] else prior
