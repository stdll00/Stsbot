"""Transparent out-of-combat guidance for Silent, applied to legal moves only."""

import json
from dataclasses import asdict, dataclass

import numpy as np
from sts_env import vocab_names

from .itinerary import MapChoices
from .itinerary import choose as route_move
from .tactics import CARDS, SOURCE, VERB

RELICS = ("", *vocab_names()["relic"])
EARLY = (
    "Blade Dance",
    "Dagger Spray",
    "Dagger Throw",
    "Dash",
    "Predator",
    "Backstab",
    "All Out Attack",
    "Glass Knife",
    "Die Die Die",
    "Eviscerate",
    "Poisoned Stab",
    "Underhanded Strike",
)
POISON = (
    "Deadly Poison",
    "Bouncing Flask",
    "Crippling Poison",
    "Poisoned Stab",
    "Noxious Fumes",
    "Corpse Explosion",
    "Envenom",
)
DISCARD = ("Acrobatics", "Prepared", "Dagger Throw", "Calculated Gamble", "Tools of the Trade")
UPGRADES = (
    "Apotheosis",
    "Wraith Form v2",
    "Well Laid Plans",
    "Footwork",
    "After Image",
    "Blade Dance",
    "Dagger Spray",
    "Noxious Fumes",
    "Neutralize",
    "Terror",
    "Predator",
    "Leg Sweep",
    "Calculated Gamble",
    "Glass Knife",
    "Backflip",
)


def stage(floor):
    return int(floor > 7) + int(floor > 16) + int(floor > 33)


def confident(scores, margin):
    """A dead heat or a small predicted advantage defers to the existing policy."""
    if len(scores) < 2:
        return None
    best, second = sorted(scores, key=scores.get, reverse=True)[:2]
    return best if scores[best] - scores[second] > margin else None


def draft_features(name, upgraded, held):
    """Public features of adding one card to the current deck. Skipping is the origin."""
    if not name:
        return {}
    x = {name: 1.0, "take": 1.0}
    if upgraded:
        x["upgraded"] = 1.0
    if name in held:
        x["duplicate"] = 1.0
        x["duplicate/" + name] = 0.5
    for key, group in (
        ("poison", POISON),
        ("discard", DISCARD),
        ("shiv", ("Blade Dance", "Cloak And Dagger", "Infinite Blades")),
    ):
        if held.intersection(group):
            x[key + "/" + name] = 0.5
    return x


@dataclass(frozen=True)
class Options:
    upgrade: float
    rewards: bool = False
    boss: bool = False
    smith: float = 0.0
    rules: bool = False
    skip: float = 0.0
    last: int = 33
    first_reward: int = 0
    selective: bool = False
    safe_relics: bool = False
    poison: bool = False
    focus: dict | None = None


class SilentGuide:
    def __init__(self, cards, relics, options):
        self.cards = cards
        self.relics = relics
        self.options = options
        if cards.shape != (4, len(CARDS)) or relics.shape != (2, len(RELICS)):
            raise ValueError("Unexpected teacher vocabulary")

    def metadata(self):
        options = asdict(self.options)
        if options["focus"] is None:
            del options["focus"]
        return {
            "guide_cards": self.cards,
            "guide_relics": self.relics,
            "guide_options": json.dumps(options, sort_keys=True, allow_nan=False),
        }

    @classmethod
    def load(cls, data):
        return cls(
            data["guide_cards"],
            data["guide_relics"],
            Options(**json.loads(str(data["guide_options"]))),
        )

    def selector(self, schema, s, offers=None):
        """Return a legal recommendation without removing the player's alternatives."""
        scope = self.options
        code = lambda kind: schema.code("decision_kind", kind)
        reward, boss, fire, select = map(
            code, ("CARD_REWARD", "BOSS_RELIC", "CAMPFIRE", "DECK_SELECT")
        )
        kinds = []
        if scope.rewards:
            kinds.append(reward)
        if scope.boss:
            kinds.append(boss)
        if scope.smith:
            kinds.extend((fire, select))
        deck = schema.code("loc", "DECK")
        upgrade = schema.code("select_purpose", "UPGRADE")
        smith = vocab_names()["campfire_option"].index("SmithOption") + 1
        bowl = schema.code("option_kind", "SINGING_BOWL")
        focus = scope.focus or {}
        approach = focus.get("approach")
        if approach:
            if offers is None:
                raise ValueError("Missing Act 3 offer model")
            kinds.extend(offers.kinds)
        routes = {act: focus[k] for act, k in ((2, "map"), (3, "map3")) if k in focus}
        if routes:
            maps = MapChoices(schema)
            kinds.append(maps.code)
        if "relic" in focus and boss not in kinds:
            kinds.append(boss)
        rest = vocab_names()["campfire_option"].index("RestOption") + 1

        def choose(obs, i):
            row = obs["scalars"][i]
            kind, floor = row[s.decision_kind], int(row[s.floor])
            if floor > scope.last and (not approach or kind not in offers.kinds):
                return None
            if routes and kind == maps.code:
                if row[s.act] in routes:
                    return route_move(maps.describe(obs, i), routes[row[s.act]])
                return None
            legal = np.flatnonzero(obs["mask"][i])
            verbs = VERB[legal]
            if len(legal) < 2:
                return None
            if approach and floor >= 34:
                move = offers.move(obs, i, legal, approach)
                if move is not None or floor > scope.last:
                    return move
            options = {
                int(a): obs["options"][i, SOURCE[a]] for a in legal[verbs == "CHOOSE_OPTION"]
            }
            if kind == fire:
                rule = focus.get("fire", {}).get(str(floor))
                if rule is not None and {rest, smith} <= {v[1] for v in options.values()}:
                    pick = smith if row[s.hp] >= rule * row[s.max_hp] else rest
                    return next(a for a, v in options.items() if v[1] == pick)
                if row[s.hp] >= scope.smith * row[s.max_hp]:
                    return next((a for a, v in options.items() if v[1] == smith), None)
                return None
            if kind == boss:
                if "relic" in focus and floor == 17 and len(options) >= 2:
                    table = focus["relic"]
                    scores = {a: table["values"].get(RELICS[v[1]], 0.0) for a, v in options.items()}
                    move = confident(scores, table["margin"])
                    if move is not None:
                        return move
                if not scope.boss:
                    return None
                values = self.relics[int(floor > 17)]
                if not options:
                    return None
                if scope.safe_relics:
                    # The base policy often rests and does not plan around a retained hand.
                    # Keep its decision unless a premium relic or an early Crown is offered.
                    candidates = {a: RELICS[v[1]] for a, v in options.items()}
                    if "Pandora's Box" in candidates.values():
                        return next(a for a, n in candidates.items() if n == "Pandora's Box")
                    if "Busted Crown" not in candidates.values() or floor > 17:
                        return None
                    allowed = {
                        a
                        for a, n in candidates.items()
                        if n not in ("Busted Crown", "Coffee Dripper", "Runic Pyramid")
                    }
                    if not allowed:
                        return None
                    return max(sorted(allowed), key=lambda a: values[options[a][1]])
                return max(options, key=lambda a: values[options[a][1]])
            cards = obs["cards"][i]
            selection = {int(a): cards[SOURCE[a]] for a in legal[verbs == "SELECT_CARD"]}
            if not selection:
                return None
            if kind == select:
                if row[s.select_purpose] != upgrade or "CONFIRM" in verbs:
                    return None
                by_name = {CARDS[c[0]]: a for a, c in selection.items()}
                table = focus.get("smith")
                if table and len(by_name) > 1:
                    scores = {a: table["values"].get(n, 0.0) for n, a in by_name.items()}
                    move = confident(scores, table["margin"])
                    if move is not None:
                        return move
                return next((by_name[n] for n in UPGRADES if n in by_name), None)
            if kind != reward:
                return None
            held = {CARDS[c[0]] for c in cards[cards[:, 1] == deck]}
            draft = focus.get("draft", {}).get(str(stage(floor))) if floor <= 33 else None
            for table in (draft, focus.get("reward3"), focus.get("reward")):
                if not table or not table["start"] <= floor <= table["end"]:
                    continue
                scores = {
                    a: reward_value(table, CARDS[c[0]], int(c[4] > 0), held, floor)
                    for a, c in selection.items()
                }
                skip = next((a for a, v in options.items() if v[0] == bowl), None)
                if skip is None:
                    skip = next((int(a) for a in legal if VERB[a] == "SKIP"), None)
                if skip is not None:
                    scores[skip] = table["skip"]
                move = confident(scores, table["margin"])
                if move is not None:
                    return move
            if floor < scope.first_reward:
                return None
            values = self.cards[stage(floor)]
            scores = {}
            for a, c in selection.items():
                name = CARDS[c[0]]
                bonus = self.bonus(name, held, floor) if scope.rules else 0
                if scope.poison:
                    if name not in self.poison_targets(held):
                        continue
                elif scope.selective and name not in self.targets(held, floor):
                    continue
                scores[a] = float(values[c[0]]) + scope.upgrade * (c[4] > 0) + bonus
            if scope.selective or scope.poison:
                return max(scores, key=scores.get) if scores else None
            skip = next((a for a, v in options.items() if v[0] == bowl), None)
            if skip is None:
                skip = next((int(a) for a in legal if VERB[a] == "SKIP"), None)
            if skip is not None:
                scores[skip] = float(values[0]) + scope.skip
            return max(scores, key=scores.get)

        return kinds, max(49, scope.last) if approach else scope.last, choose

    def bind(self, encode, schema):
        s = encode.scalars
        offers = None
        if (self.options.focus or {}).get("approach"):
            from .approach import Offers

            offers = Offers(schema, s)
        kinds, last, choose = self.selector(schema, s, offers)

        def guarded(obs):
            states = obs["scalars"]
            candidates = np.isin(states[:, s.decision_kind], kinds) & (states[:, s.floor] <= last)
            mask = None
            for i in np.flatnonzero(candidates):
                action = choose(obs, i)
                if action is None:
                    continue
                if mask is None:
                    mask = obs["mask"].copy()
                mask[i] = 0
                mask[i, action] = 1
            return encode(dict(obs, mask=mask) if mask is not None else obs)

        return guarded

    @staticmethod
    def poison_targets(held):
        picks = {
            "Adrenaline",
            "Footwork",
            "Apotheosis",
            "Corpse Explosion",
            "Noxious Fumes",
            "Bouncing Flask",
            "Leg Sweep",
        }
        if held.intersection(POISON):
            picks.add("Catalyst")
        return picks

    @staticmethod
    def targets(held, floor):
        picks = {"Adrenaline", "After Image", "Wraith Form v2", "Apotheosis", "Corpse Explosion"}
        if floor <= 12 and len(held.intersection(EARLY)) < 2:
            picks.update(EARLY)
        picks.update({"Footwork", "Noxious Fumes", "Leg Sweep", "PiercingWail", "Terror"} - held)
        if held.intersection(POISON):
            picks.add("Catalyst")
        return picks

    @staticmethod
    def bonus(name, held, floor):
        # Only public deck contents are used. A synergy payoff needs an enabler.
        if name == "Catalyst":
            return 2.0 if held.intersection(POISON) else -6.0
        if name in (
            "Reflex",
            "Tactician",
            "Eviscerate",
            "Underhanded Strike",
        ) and not held.intersection(DISCARD):
            return -3.0
        if name in ("Accuracy", "Finisher") and not held.intersection(
            ("Blade Dance", "Cloak And Dagger")
        ):
            return -4.0
        if floor <= 12 and name in EARLY and len(held.intersection(EARLY)) < 2:
            return 2.0
        if (
            name in ("Footwork", "Noxious Fumes", "PiercingWail", "Leg Sweep", "Corpse Explosion")
            and name not in held
        ):
            return 1.5
        if name in ("Terror", "Well Laid Plans", "Backstab") and name in held:
            return -2.0
        return 0.0


def reward_value(table, name, upgraded, held, floor):
    """Optionally retain the guide's penalties for unsupported combinations."""
    if "weights" in table:
        x = draft_features(name, upgraded, held)
        score = sum(table["weights"].get(k, 0.0) * v for k, v in x.items())
    else:
        score = table["values"].get(name, 0.0) + table["upgrade"] * upgraded
    if table.get("preserve"):
        score += min(0.0, SilentGuide.bonus(name, held, floor))
    return score
