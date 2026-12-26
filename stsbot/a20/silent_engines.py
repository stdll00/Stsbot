"""Public decisions for Silent poison, After Image and Wraith Form continuations."""

import numpy as np

from .heart_patterns import evaluate
from .silent_guide import POISON
from .tactics import CARDS, SOURCE, VERB

COPIES = ("Burst", "Night Terror")
IMAGE = "After Image"
WRAITH = "Wraith Form v2"
CATALYST = "Catalyst"


def count(deck, *names):
    return sum(deck.get(k, 0) + deck.get(k + "+", 0) for k in names)


def alternative(deck, options, prior, chosen, upgrade):
    """Propose at most one alternative to the staged decision."""
    old = options[chosen].removesuffix("+")
    sources = count(deck, *POISON)
    catalysts = count(deck, CATALYST)
    if upgrade:
        # Only redirect an existing single upgrade. Never initiate smithing or cancel a rest.
        if old in ("Apotheosis", WRAITH, IMAGE, CATALYST):
            return None
        for card in (CATALYST, WRAITH, IMAGE):
            if card == CATALYST and not sources:
                continue
            if card == IMAGE and deck.get(IMAGE + "+", 0) and count(deck, IMAGE) < 2:
                continue
            for action, name in options.items():
                if name == card and deck.get(name, 0):
                    return action, "upgrade"
        return None

    # Restore the original model's pick when a speculative override bought a copy
    # effect but the actual poison multiplier was still missing.
    if chosen != prior and old in COPIES and not catalysts:
        return prior, "restore"
    if old in (IMAGE, WRAITH, CATALYST, "Apotheosis") or (old in COPIES and catalysts):
        return None

    best = None
    for action, name in options.items():
        if action == chosen:
            continue
        card = name.removesuffix("+")
        if card == IMAGE and count(deck, IMAGE) < 2:
            label, score = "image", 10 if count(deck, IMAGE) else 6
        elif card == WRAITH and count(deck, WRAITH) < 2:
            label, score = "cover", 7
        elif card == CATALYST and sources and catalysts < 2:
            label, score = "catalyst", 8
        elif card in POISON and catalysts and sources < 2 and old not in POISON:
            label, score = "source", 4
        else:
            continue
        value = score + int(name.endswith("+"))
        if best is None or value > best[0]:
            best = value, action, label
    return best[1:] if best else None


def change(deck, name, upgrade):
    after = deck.copy()
    if name:
        if upgrade:
            after[name] -= 1
            name += "+"
        after[name] += 1
    return after


class SilentEngines:
    def __init__(self, offers, schema):
        if offers.hero != "silent":
            raise ValueError("Expected Silent")
        self.offers = offers
        self.s = offers.s
        self.select = schema.code("decision_kind", "DECK_SELECT")
        self.upgrade = schema.code("select_purpose", "UPGRADE")

    def upgrades(self, obs):
        s = obs["scalars"]
        return (
            (s[:, self.s["decision_kind"]] == self.select)
            & (s[:, self.s["select_purpose"]] == self.upgrade)
            & (s[:, self.s["select_max"]] == 1)
            & (s[:, self.s["floor"]] >= 16)
            & (s[:, self.s["floor"]] < 50)
        )

    def propose(self, obs, i, prior, chosen):
        state = obs["scalars"][i]
        floor = int(state[self.s["floor"]])
        if not 16 <= floor < 50:
            return None
        kind = state[self.s["decision_kind"]]
        upgrade = kind == self.select
        if upgrade:
            if state[self.s["select_purpose"]] != self.upgrade or state[self.s["select_max"]] != 1:
                return None
            legal = np.flatnonzero(obs["mask"][i])
            if len(legal) < 2 or not (VERB[legal] == "SELECT_CARD").all():
                return None
            inventory = self.offers.inventory(obs, i)
            if not inventory:
                return None
            deck, relics = inventory
            options = {}
            for a in legal:
                c = obs["cards"][i, SOURCE[a]]
                if not c[4]:
                    options[int(a)] = CARDS[c[0]]
            if chosen not in options or not deck.get(options[chosen], 0):
                return None
        elif kind == self.offers.reward:
            reward = self.offers.reward_options(obs, i, prior)
            if not reward:
                return None
            deck, relics, options = reward
        else:
            return None
        if chosen not in options:
            return None
        candidate = alternative(deck, options, prior, chosen, upgrade)
        if candidate is None:
            return None
        action, label = candidate
        old, new = options[chosen], options[action]
        if old == new:
            return None

        def score(name):
            return sum(evaluate("silent", change(deck, name, upgrade), relics).values())

        return {
            "action": int(action),
            "kind": label,
            "old": old,
            "new": new,
            "gain": score(new) - score(old),
            "floor": floor,
            "hp": int(state[self.s["hp"]]),
            "max_hp": int(state[self.s["max_hp"]]),
            "size": sum(deck.values()),
            "poison": count(deck, *POISON),
            "catalyst": count(deck, CATALYST),
            "triple": deck.get(CATALYST + "+", 0),
            "copies": count(deck, *COPIES),
            "image": count(deck, IMAGE),
            "cover": count(deck, WRAITH),
            "snecko": "Snecko Eye" in relics,
            "pyramid": "Runic Pyramid" in relics,
        }


def features(p):
    hp = p["hp"] / p["max_hp"] - 0.5
    new = p["new"].removesuffix("+")
    old = p["old"].removesuffix("+")
    kind = p["kind"]
    late = int(p["floor"] >= 33)
    x = {
        "bias": 1,
        "hp": hp,
        "size": (p["size"] - 20) / 12,
        "floor": p["floor"] / 50,
        "late": late,
        "boss": int(p["floor"] in (16, 33)),
        "gain": p["gain"] / 6,
        "skip": int(not old),
        "upgraded": int(p["new"].endswith("+")),
        f"new:{new}": 1,
        f"old:{old}": 1,
        f"kind:{kind}": 1,
        f"kind:{kind}:{new}": 1,
        f"hp:{kind}": hp,
        f"late:{kind}": late,
    }
    for k in ("poison", "catalyst", "triple", "copies", "image", "cover", "snecko", "pyramid"):
        x[k] = min(2, int(p[k]))
        x[f"{kind}:{k}"] = x[k]
    return x


def accept(policy, p):
    if not 16 <= p["floor"] < 50 or p["kind"] not in policy["kinds"]:
        return False
    if p["floor"] > policy.get("last_floor", 49):
        return False
    if policy.get("catalyst_only"):
        return p["kind"] == "upgrade" and p["new"] == CATALYST
    x = features(p)

    def predict(key):
        return sum(v * policy[key].get(k, 0.0) for k, v in x.items())

    survival = predict("survival")
    bonus = np.clip(predict("credit"), -10, 10)
    weight = policy["weights"][int(p["floor"] >= 33)]
    return bool(survival >= policy["minimum"] and survival + weight * bonus > policy["margin"])
