"""Rank legal map branches for the Silent using public route information."""

import numpy as np

from .tactics import SOURCE, VERB

COLUMNS = (
    "end_monster_min",
    "end_monster_max",
    "end_elite_min",
    "end_elite_max",
    "end_rest_min",
    "end_rest_max",
    "end_shop_max",
    "end_event_max",
    "rest_monster_min",
    "rest_elite_min",
    "rest_none",
    "needs_wing",
    "next_shop_min",
    "next_rest_min",
    "next_elite_min",
    "next_event_min",
    "campfire_fights_min",
    "early_elite_min",
    "early_rest_max",
    "late_rest_max",
    "rested_elite_max",
)


class MapChoices:
    def __init__(self, schema):
        self.state = {c.name: c.offset for c in schema["scalars"].columns}
        self.code = schema.code("decision_kind", "MAP")
        self.option = schema.code("option_kind", "MAP")
        self.symbol = schema.col("paths", "symbol")
        self.green = schema.col("paths", "green_key")
        self.rooms = schema.enums["room_symbol"]
        self.cols = [schema.col("paths", c) for c in COLUMNS]
        self.potion = schema.col("potions", "potion_id")

    def active(self, obs, act=2):
        st = obs["scalars"]
        return (st[:, self.state["act"]] == act) & (st[:, self.state["decision_kind"]] == self.code)

    def describe(self, obs, i):
        moves = [
            int(m)
            for m in np.flatnonzero(obs["mask"][i])
            if VERB[m] == "CHOOSE_OPTION" and obs["options"][i, SOURCE[m], 0] == self.option
        ]
        if len(moves) < 2:
            return None
        st = obs["scalars"][i]
        row = {
            k: int(st[self.state[k]])
            for k in ("floor", "hp", "max_hp", "gold", "deck_size", "energy_master")
        }
        row["potions"] = int((obs["potions"][i, :, self.potion] > 0).sum())
        paths = obs["paths"][i, SOURCE[moves] + 1]
        row["options"] = [
            {"move": m, "room": self.rooms[path[self.symbol]], "path": path[self.cols].tolist()}
            for m, path in zip(moves, paths, strict=True)
        ]
        if st[self.state["act"]] == 3:
            row["has_green"] = int(st[self.state["emerald_key"]])
            for a, path in zip(row["options"], paths, strict=True):
                a["green"] = int(path[self.green])
        return row


def features(row):
    """The first block describes reachable rooms. Later blocks interact with current resources."""
    path = np.asarray([a["path"] for a in row["options"]], dtype=np.float64)
    rooms = np.asarray([a["room"] for a in row["options"]])
    kinds = np.column_stack(
        [rooms == r for r in ("MONSTER", "ELITE", "EMERALD", "REST", "SHOP", "EVENT")]
    )
    base = np.column_stack([kinds, path.clip(0, 6) * 0.45])
    third = "has_green" in row
    if third:
        needed = 1 - row["has_green"]
        base = np.column_stack(
            [
                base,
                needed * (rooms == "EMERALD"),
                [needed * (a["green"] == 1) for a in row["options"]],
            ]
        )
    health = row["hp"] / row["max_hp"]
    context = np.asarray(
        [
            1.0,
            (health - 0.5) * 1.4,
            min(row["gold"], 250) / 250 - 0.5,
            (row["potions"] - 1) * 0.4,
            (row["energy_master"] - 3.5) * 0.45,
            (row["floor"] - (40 if third else 23)) / 12,
        ]
    )
    return (base[:, None, :] * context[None, :, None]).reshape(len(base), -1)


def choose(row, table):
    if not row:
        return None
    scores = features(row) @ np.asarray(table["weights"])
    order = np.argsort(-scores, kind="stable")
    if scores[order[0]] - scores[order[1]] <= table["margin"]:
        return None
    return row["options"][order[0]]["move"]
