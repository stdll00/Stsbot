"""Watcher combat and routing, using only public state and sampled search branches."""

import numpy as np
from sts_env import vocab_names

from .tactics import CARDS, SOURCE, VERB
from .turn import TurnSearch

BOSS_SWAP = vocab_names()["neow_type"].index("BOSS_RELIC") + 1
DRAFT = (
    "Apotheosis",
    "Tantrum",
    "Wallop",
    "TalkToTheHand",
    "Conclude",
    "BowlingBash",
    "FearNoEvil",
    "Scrawl",
    "EmptyFist",
    "CarveReality",
    "CutThroughFate",
    "MentalFortress",
    "WheelKick",
    "Vault",
    "FlurryOfBlows",
    "SandsOfTime",
    "BattleHymn",
    "InnerPeace",
    "Adaptation",
    "Consecrate",
    "Crescendo",
    "FollowUp",
    "SashWhip",
    "Halt",
    "Protect",
    "DeceiveReality",
    "EmptyBody",
    "Ragnarok",
    "CrushJoints",
    "JustLucky",
)


class WatcherSearch(TurnSearch):
    """Value setup for future stance transitions and multi-hit attacks."""

    def __init__(self, games):
        super().__init__(games)
        self.weights = np.zeros((2, len(self.powers) + 1))
        for name, value in {
            "Strength": 5,
            "Dexterity": 4,
            "Adaptation": 7,
            "Controlled": 6,
            "BattleHymn": 10,
            "LikeWaterPower": 4,
            "Energized": 6,
        }.items():
            self.weights[0, self.powers[name]] = value
        for name, value in {"BlockReturnPower": 7, "Vulnerable": 6, "Weakened": 3}.items():
            self.weights[1, self.powers[name]] = value

    def _potential(self, out):
        p = out["powers"]
        value = (self.weights[(p[:, :, 0] != 0).astype(int), p[:, :, 1]] * p[:, :, 2]).sum(1)
        state = out["scalars"]
        stance = state[:, self.s["stance"]]
        # Calm supplies two energy on exit. Avoid leaving Wrath unprepared.
        return (
            value
            + 8 * (stance == self.calm)
            - 3 * (stance == self.wrath)
            + 0.5 * state[:, self.s["hp"]]
        )


def route(rules, obs, i, kind, state, fallback):
    """Prefer flexible energy, early area damage and routes with a rest before bosses."""
    if kind not in ("NEOW", "CAMPFIRE", "MAP", "SHOP", "CARD_REWARD", "DECK_SELECT"):
        return fallback
    s = rules.s
    legal = np.flatnonzero(obs["mask"][i])
    options = [a for a in legal if VERB[a] == "CHOOSE_OPTION"]
    if kind == "NEOW":
        return next((a for a in options if obs["options"][i, SOURCE[a], 1] == BOSS_SWAP), fallback)
    if kind == "CAMPFIRE":
        if state[s["floor"]] in (15, 32) and state[s["max_hp"]] - state[s["hp"]] >= 11:
            return next(
                (a for a in options if rules.camp[obs["options"][i, SOURCE[a], 1]] == "RestOption"),
                fallback,
            )
        return fallback
    if kind == "MAP":
        act = state[s["act"]]
        if not options or act > 2:
            return fallback

        def value(a):
            path = obs["paths"][i, SOURCE[a] + 1]

            def cost(k):
                return int(path[rules.schema.col("paths", k)])

            symbol = rules.schema.enums["room_symbol"][cost("symbol")]
            room = {
                "REST": 3,
                "MONSTER": 1 if state[s["floor"]] < 5 else 0,
                "EVENT": 0.5 if act == 1 else 2,
                "ELITE": -3,
                "EMERALD": -4,
                "SHOP": 2 if state[s["gold"]] >= 130 else -1,
            }.get(symbol, 0)
            return (
                room
                + 1.5 * cost("end_rest_max")
                - 2 * cost("end_elite_min")
                - (0 if act == 1 else 0.8 * cost("end_monster_min"))
            )

        return max(options, key=value)
    rows = obs["cards"][i]
    offers = {CARDS[rows[SOURCE[a], 0]]: a for a in legal if VERB[a] == "SELECT_CARD"}
    if kind == "DECK_SELECT":
        if state[s["select_purpose"]] != rules.schema.code("select_purpose", "UPGRADE"):
            return fallback
        order = ("Eruption", "EmptyFist", "Wallop", "BowlingBash", "Conclude", "Vigilance", *DRAFT)
    elif kind == "SHOP":
        order = DRAFT[:15]
    else:
        ids = rows[rows[:, 1] == rules.schema.code("loc", "DECK"), 0]
        deck = {CARDS[j] for j in ids}
        order = (c for c in DRAFT if c not in deck or c in DRAFT[:10])
    return next((offers[c] for c in order if c in offers), fallback)
