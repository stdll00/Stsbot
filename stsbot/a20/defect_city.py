"""Compare a City boss card with the existing Defect draft and with skipping."""

import json
from collections import Counter
from functools import cache

import numpy as np

from .defect_boss import MODELS
from .tactics import CARDS, SOURCE, VERB

FROST = ("Cold Snap", "Glacier", "Coolheaded", "Chill", "Rainbow")


@cache
def learned_weights():
    return json.loads((MODELS / "act2-rare.json").read_text(encoding="utf8"))["weights"]


@cache
def endgame_weights():
    return json.loads((MODELS / "endgame.json").read_text(encoding="utf8"))


def deck_counts(pool, deck_loc):
    counts = Counter()
    for c in pool[pool[:, 1] == deck_loc]:
        counts[CARDS[c[0]]] += int(c[3])
    return counts


def offers(obs, i):
    return {
        int(a): "SKIP" if VERB[a] == "SKIP" else CARDS[obs["cards"][i, SOURCE[a], 0]]
        for a in np.flatnonzero(obs["mask"][i])
        if VERB[a] in ("SELECT_CARD", "SKIP")
    }


def features(options, prior, deck, energy):
    """Public, pre-pick interactions. Smaller scales shrink sparse effects more."""
    focus = deck["Defragment"] + deck["Biased Cognition"]
    frost = sum(deck[c] for c in FROST)
    result = {}
    for action, card in options.items():
        row = {}
        if action == prior:
            row["prior"] = 0.7
        if focus and frost >= 2:
            row[f"orbs/{card}"] = 0.7
        if deck["Biased Cognition"]:
            row[f"bias/{card}"] = 0.7
        if card != "SKIP":
            row[f"card/{card}"] = 1.0
            if deck[card]:
                row["duplicate"] = 0.5
                row[f"duplicate/{card}"] = 0.5
            if energy > 3:
                row["energy"] = 0.6
            if deck.total() >= 28:
                row["large"] = 0.6
            if focus:
                row["focus"] = 0.6
        result[action] = row
    return result


def recommend(design, prior, weights):
    """Keep the previous policy's pick unless another move leads by more than four points."""
    scores = {a: sum(weights.get(k, 0.0) * v for k, v in row.items()) for a, row in design.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > scores[prior] + 0.04 else prior
