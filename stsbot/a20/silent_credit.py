"""Silent reward policy learned from paired continuations of the same public offers."""

import numpy as np

from .build import DeckView, context, features
from .tactics import CARDS, SOURCE, VERB


class RewardView:
    def __init__(self, schema):
        self.reward = schema.code("decision_kind", "CARD_REWARD")
        self.deck = DeckView(schema)
        self.s = {c.name: c.offset for c in schema["scalars"].columns}

    def describe(self, obs, i):
        state = obs["scalars"][i]
        if state[self.s["decision_kind"]] != self.reward or state[self.s["obs_overflow"]]:
            return None
        row = self.deck.describe(obs, i)
        for k in ("floor", "act", "hp", "max_hp", "energy_master", "deck_size"):
            row[k] = int(state[self.s[k]])
        if not 1 <= row["floor"] < 50 or sum(row["counts"].values()) != row["deck_size"]:
            return None
        candidates = []
        for a in np.flatnonzero(obs["mask"][i]):
            if VERB[a] == "SELECT_CARD":
                c = obs["cards"][i, SOURCE[a]]
                candidates.append((int(a), CARDS[c[0]], int(c[self.deck.up] > 0)))
            elif VERB[a] == "SKIP":
                candidates.append((int(a), "", 0))
        names = [n for _, n, _ in candidates]
        if "" not in names or len(candidates) < 2:
            return None
        row.update(
            names=names, up=[u for _, _, u in candidates], choices=[a for a, _, _ in candidates]
        )
        return row


def design(row):
    """Keep the input to the scorer independent of the parent ID, RNG and rollout results."""
    state = context(row)
    state["late"] = (row["floor"] - 25) / 24
    result = []
    for n, up in zip(row["names"], row["up"], strict=True):
        x = features(row, n, up, state)
        x["stage/" + str(row["act"]) + "/" + (n or "skip")] = 0.5
        if n:
            x["extra/" + n] = 0.5 * float(n in row["counts"])
        result.append(x)
    return result


def advantages(row, policy):
    """Estimate each candidate's change in weighted milestone score vs skip, scaled by 100."""
    weights = policy["weights"]
    scores = [sum(v * weights.get(k, 0.0) for k, v in x.items()) for x in design(row)]
    skip = scores[row["names"].index("")]
    return [100 * (s - skip) for s in scores]


def recommend(row, prior, policy):
    """Use only the public offer, and keep the original move on small differences."""
    choices = row["choices"]
    if prior not in choices or row["floor"] < policy["first_floor"]:
        return prior, 0.0
    scores = advantages(row, policy)
    best = int(np.argmax(scores))
    gain = scores[best] - scores[choices.index(prior)]
    if gain <= policy["margin"]:
        return prior, 0.0
    return choices[best], gain
