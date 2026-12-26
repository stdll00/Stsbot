"""Watcher combat and routing, using only public state and sampled search branches."""

import numpy as np

from .tactics import CARDS, RELICS, SOURCE, VERB, boss_swap
from .turn import TurnSearch

PANDORA = RELICS.index("Pandora's Box")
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


# Keep Pandora decks small enough to cycle Calm, Wrath and Rushdown.
CYCLE_UPGRADES = (
    "Eruption",
    "Adaptation",
    "MentalFortress",
    "TalkToTheHand",
    "Scrawl",
    "Vault",
    "Tantrum",
    "Vigilance",
    "Wallop",
    "EmptyMind",
    "FearNoEvil",
)
REMOVE = [
    "Normality",
    "Regret",
    "Doubt",
    "Shame",
    "Pain",
    "Decay",
    "Injury",
    "Clumsy",
    "Writhe",
    "Parasite",
    "Strike_P",
    "Defend_P",
    "SignatureMove",
    "Collect",
    "MasterReality",
    "Wish",
    "Alpha",
    "WreathOfFlame",
    "Worship",
    "Judgement",
    "Ragnarok",
    "Swivel",
    "Prostrate",
    "Study",
    "LikeWater",
    "WindmillStrike",
    "BattleHymn",
    "Fasting2",
    "Perseverance",
    "Establishment",
    "Weave",
    "Nirvana",
    "Conclude",
    "SandsOfTime",
    "ReachHeaven",
    "ConjureBlade",
    "ForeignInfluence",
    "WaveOfTheHand",
    "DeceiveReality",
    "Halt",
    "FlyingSleeves",
    "Protect",
    "EmptyBody",
    "FollowUp",
    "JustLucky",
    "Consecrate",
    "Sanctity",
    "CutThroughFate",
    "WheelKick",
    "SashWhip",
    "EmptyFist",
    "Vigilance",
]
CORE = (
    "Apotheosis",
    "Adaptation",
    "MentalFortress",
    "InnerPeace",
    "FearNoEvil",
    "TalkToTheHand",
    "Tantrum",
    "Scrawl",
    "Vault",
    "Wallop",
    "DeusExMachina",
)
SUPPORT = ("EmptyMind", "CutThroughFate", "FlurryOfBlows")
DAMAGE = ("BowlingBash", "WheelKick", "EmptyFist", "Conclude")
TWO_COPIES = {"Vault", "Adaptation", "MentalFortress", "Scrawl", "TalkToTheHand", "Wallop"}
SHOP_RELICS = (
    "Bag of Preparation",
    "Membership Card",
    "Vajra",
    "Shuriken",
    "Kunai",
    "OrangePellets",
    "Incense Burner",
    "FossilizedHelix",
    "TungstenRod",
    "Torii",
    "Anchor",
    "HornCleat",
    "Pantograph",
    "Oddly Smooth Stone",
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

        self.stance_weights = self.weights.copy()
        for name, value in {
            "Adaptation": 15,
            "Controlled": 7,
            "Strength": 10,
            "Dexterity": 7,
            "DevaForm": 16,
            "Draw Card": 4,
        }.items():
            self.stance_weights[0, self.powers[name]] = value
        self.stance_weights[1, self.powers["BlockReturnPower"]] = 20

    def _potential(self, out):
        p = out["powers"]
        weights = self.stance_weights if self.ascent else self.weights
        value = (weights[(p[:, :, 0] != 0).astype(int), p[:, :, 1]] * p[:, :, 2]).sum(1)
        state = out["scalars"]
        stance = state[:, self.s["stance"]]
        # Calm supplies two energy on exit. Avoid leaving Wrath unprepared.
        return (
            value
            + 8 * (stance == self.calm)
            - 3 * (stance == self.wrath)
            + (1.5 if self.ascent else 0.5) * state[:, self.s["hp"]]
        )

    def _forecast_cost(self, out, owners, ended):
        """Anticipate the Heart's initial attack after its five status cards."""
        if not self.ascent:
            return 0
        s = self.s
        current = self.games.observe()["scalars"][owners]
        heart = current[:, s["floor"]] == (56 if self.games.ascension == 20 else 55)
        if not heart.any():
            return 0
        state = out["scalars"]
        stance = state[:, s["stance"]]
        opening = (
            ended
            & (current[:, s["turn"]] < 4)
            & (current[:, s["incoming_max"]] == 0)
            & (state[:, s["incoming_max"]] > 0)
        )
        # Vault can delay Debilitate. On the first real turn end, prefer
        # Calm and enough cards left to dilute the five statuses. Use
        # counts on sampled branches, never the actual draw order.
        penalty = 120 * (stance == self.wrath) + 10 * (stance != self.calm)
        penalty += 30 * np.maximum(5 - state[:, s["draw_size"]], 0)
        return heart * (opening * penalty - 4 * state[:, s["hp"]])


def route(rules, obs, i, kind, state, fallback):
    """Prefer flexible energy, early area damage and routes with a rest before bosses."""
    if kind not in ("NEOW", "CAMPFIRE", "MAP", "SHOP", "CARD_REWARD", "DECK_SELECT"):
        return fallback
    s = rules.s
    legal = np.flatnonzero(obs["mask"][i])
    options = [a for a in legal if VERB[a] == "CHOOSE_OPTION"]
    if kind == "NEOW":
        return boss_swap(obs, i, fallback)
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
    if rules.ascent and PANDORA in obs["relics"][i, :, 0]:
        if kind == "DECK_SELECT":
            purpose = rules.schema.enums["select_purpose"][state[s["select_purpose"]]]
            if purpose == "UPGRADE":
                order = (*CYCLE_UPGRADES, *DRAFT)
            elif purpose in ("REMOVE", "TRANSFORM"):
                order = REMOVE
            else:
                return fallback
            return next((offers[c] for c in order if c in offers), fallback)
        leave = next((a for a in legal if VERB[a] == "SKIP"), fallback)
        if kind == "SHOP":
            leave = _shop(rules.schema, obs["options"][i], options, leave)
        return _cycle(rows, rules.schema.code("loc", "DECK"), offers, leave)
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


def _cycle(rows, deck_loc, offers, fallback):
    """Stop drafting filler once the deck can draw with stance changes."""
    deck = {}
    for row in rows[rows[:, 1] == deck_loc]:
        card = CARDS[row[0]]
        deck[card] = deck.get(card, 0) + int(row[3])
    order = CORE
    if "Adaptation" not in deck:
        order += SUPPORT
        if "Tantrum" not in deck:
            order += DAMAGE
    for card in order:
        limit = 2 if card in TWO_COPIES else 1
        if card in offers and deck.get(card, 0) < limit:
            return offers[card]
    return fallback


def _shop(schema, rows, options, leave):
    """Take useful scaling or mitigation before paying for card removal."""
    relic = schema.code("option_kind", "SHOP_RELIC")
    purge = schema.code("option_kind", "SHOP_PURGE")
    offers = {}
    for action in options:
        kind, content = rows[SOURCE[action], :2]
        if kind == relic:
            offers[RELICS[content]] = action
        elif kind == purge:
            leave = action
    return next((offers[k] for k in SHOP_RELICS if k in offers), leave)
