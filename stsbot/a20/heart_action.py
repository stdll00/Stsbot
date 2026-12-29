"""Public features at an action fork. The teacher and live policy use the same map."""

import numpy as np

from .review import V
from .tactics import SOURCE, VERB


def move_features(obs, action):
    """Represent the legal choice by its meaning, never by hand slot or seed."""
    if not obs["mask"][action]:
        raise ValueError("Illegal training or inference action")
    s = obs["scalars"]
    verb = str(VERB[action])
    row = SOURCE[action]
    name = verb
    features = {f"verb/{verb}": 1.0}
    if verb in ("PLAY", "SELECT_CARD"):
        card = obs["cards"][row]
        name = V["card"][card[0]]
        # Playing a card and selecting it to discard must not share a coefficient.
        if verb == "SELECT_CARD":
            verb += f"/{s[20]}"
        else:
            cost = card[6]
            features[f"cost/{min(4, cost)}"] = 0.5
            features["last_energy"] = float(cost == s[7] and cost > 0)
            features["damage"] = min(60, max(0, int(card[8]))) / 30
            features["block"] = min(40, max(0, int(card[10]))) / 20
        if card[4]:
            features[f"upgrade/{verb}/{name}"] = 0.4
    elif verb == "USE_POTION":
        name = V["potion"][obs["potions"][row, 1]]
    key = f"{verb}/{name}"
    features[f"action/{key}"] = 1.0
    features[f"stance/{s[61]}/{key}"] = 0.5
    features[f"early/{int(s[9] <= 3)}/{key}"] = 0.5
    if not s[17] and s[67] > s[6]:
        features[f"exposed/{key}"] = 0.6
    return {k: v for k, v in features.items() if v}


def preference(obs, action, weights):
    return sum(v * weights.get(k, 0) for k, v in move_features(obs, action).items())


def pair_key(prior, alternative):
    """The ordered pair of public action names. No slot or battle identity."""
    return f"support/{prior}|{alternative}"


def advise(obs, legal, costs, weights, scale, *, matched=False):
    """Use a bounded learned preference when sampled returns are close."""
    moves = [move_features(obs, a) for a in legal]
    if matched:
        best = int(np.argmin(costs))
        keys = [next(k for k in move if k.startswith("action/")) for move in moves]
        allowed = [
            i == best or weights.get(pair_key(keys[best], key), 0) > 0 for i, key in enumerate(keys)
        ]
        costs = np.where(allowed, costs, np.inf)
    logits = np.array([sum(v * weights.get(k, 0) for k, v in move.items()) for move in moves])
    # Opposite extremes can shift relative regret by at most twice the scale.
    return int(legal[np.argmin(costs - scale * np.tanh(logits))])
