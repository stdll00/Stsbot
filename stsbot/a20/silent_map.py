"""Learn Silent route preferences from alternative exits at the same map node."""

import numpy as np

from .build import DeckView
from .keys import KeyGuard
from .tactics import SOURCE, VERB

COUNTS = (
    "end_monster_min",
    "end_elite_min",
    "end_rest_max",
    "end_shop_max",
    "end_event_max",
    "rest_monster_min",
    "rest_elite_min",
    "late_rest_max",
    "early_elite_max",
    "rested_elite_max",
)


class PathView:
    """Public alternatives only. Path row zero describes the current room."""

    def __init__(self, schema):
        self.guard = KeyGuard(schema)
        self.s = self.guard.s
        self.deck = DeckView(schema)
        self.symbols = schema.enums["room_symbol"]
        self.columns = [c.name for c in schema["paths"].columns]

    def describe(self, obs, i):
        state, s = obs["scalars"][i], self.s
        if (
            state[s["decision_kind"]] != self.guard.choices["MAP"]
            or state[s["obs_overflow"]]
            or not 1 <= state[s["act"]] <= 3
        ):
            return None
        current = {k: v[i] for k, v in obs.items()}
        moves = [
            int(m)
            for m in np.flatnonzero(current["mask"])
            if VERB[m] == "CHOOSE_OPTION" and not self.guard.restrict(current, m)
        ]
        if len(moves) < 2:
            return None
        paths = current["paths"][SOURCE[moves] + 1]
        if (paths == paths[0]).all():
            return None
        row = self.deck.describe(obs, i)
        for key in (
            "floor",
            "act",
            "gold",
            "hp",
            "max_hp",
            "deck_size",
            "energy_master",
            "emerald_key",
            "ruby_key",
            "sapphire_key",
            "potion_slots",
        ):
            row[key] = int(state[s[key]])
        row.update(
            potions=int(np.count_nonzero(current["potions"][:, self.guard.potion_id])),
            choices=moves,
            names=[self.symbols[p[self.guard.symbol]] for p in paths],
            paths=paths.tolist(),
        )
        return row


def design(row, columns):
    """Score rooms and reachable paths in the context of health, gold and relics."""
    act = row["act"]
    maximum = max(1, row["max_hp"])
    hp = row["hp"]
    reserve = min(1.0, (hp / maximum - 0.55) * 2.5)
    money = min(1.0, (row["gold"] - 135) / 120)
    deficit = min(1.0, (maximum - hp) / 23)
    need_key = float(not row["emerald_key"])
    state = {
        "pot": min(1.0, row["potions"] / 2),
        "scarce": float(len(row["relics"]) < act * 3),
        "healthy": float(hp >= 0.7 * maximum),
        "gold": float(row["gold"] >= 225),
        "energy": row["energy_master"] - 3,
        "age": (row["deck_size"] - 21) / 10,
        "safe": float(hp < 26),
        "surplus": float(hp >= maximum - 9),
        "key": need_key,
    }
    features = []
    for room, path in zip(row["names"], row["paths"], strict=True):
        p = dict(zip(columns, path, strict=True))
        x = {
            "room/" + room: 1.0,
            f"act/{act}/{room}": 0.8,
            "health/" + room: reserve * 0.6,
            "money/" + room: money * 0.6,
            "emerald": need_key * (p["green_key"] == 1),
            "needs_wing": p["needs_wing"] * 0.3,
            "danger": float(room in ("ELITE", "EMERALD")) * (1 - reserve),
            "heal": float(room == "REST") * deficit,
            "shop": float(room == "SHOP" and row["gold"] >= 160),
        }
        for column in COUNTS:
            x[column] = min(5, max(0, p[column])) * 0.4
            x[f"{act}/{column}"] = x[column] * 0.8
        x[f"{act}/green"] = x["emerald"]
        x["elite/hp"] = x["end_elite_min"] * reserve
        x["elite/now"] = x["rest_elite_min"] * reserve
        x["shop/wealth"] = x["end_shop_max"] * money
        x["rest/now"] = x["rest_monster_min"] * deficit
        x["rest/red"] = x["end_rest_max"] * (1 - row["ruby_key"])
        for name, value in dict(state, distance=p["to_boss"] / 15).items():
            x[f"{room}/{name}"] = 0.5 * value
            x["elite/" + name] = 0.2 * p["end_elite_min"] * value
            x["events/" + name] = 0.1 * p["end_event_max"] * value
        features.append(x)
    return features


def recommend(row, prior, policy):
    """Protect the established key route before choosing among the alternatives."""
    moves = row["choices"]
    if prior not in moves or (row["act"] == 3 and not row["emerald_key"]):
        return prior
    columns = policy["columns"]
    green = columns.index("green_key")
    keep_key = (
        row["act"] == 1 and not row["emerald_key"] and row["paths"][moves.index(prior)][green] == 1
    )
    weights = policy["weights"]
    scores = {
        move: sum(weights.get(k, 0.0) * v for k, v in x.items())
        for move, path, x in zip(moves, row["paths"], design(row, columns), strict=True)
        if not keep_key or path[green] == 1
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > scores[prior] + policy["margin"] else prior


class SilentMap:
    def __init__(self, schema, policy):
        self.view = PathView(schema)
        if policy["columns"] != self.view.columns:
            raise ValueError("Path columns differ from the training schema")
        self.policy = policy

    def choose(self, obs, prior):
        if VERB[prior] != "CHOOSE_OPTION":
            return prior
        row = self.view.describe({k: v[None] for k, v in obs.items()}, 0)
        return recommend(row, prior, self.policy) if row else prior
