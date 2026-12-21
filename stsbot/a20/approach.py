"""Score the Silent's Act 3 offers from the visible deck, energy and health."""

from sts_env import vocab_names

from .build import DeckView, design, preserve
from .tactics import CARDS, RELICS, SOURCE, VERB

OPTIONS = ("", *vocab_names()["campfire_option"])
FIRES = ("RestOption", "SmithOption", "RecallOption")


def features(row, name, upgraded):
    """Sparse public features shared by the paired regression and live scorer."""
    kind = row["kind"]
    key = name or "skip"
    x = {key: 1.0}
    hp = row["hp"] / max(row["max_hp"], 1)
    if kind == "fire":
        missing = 1 - hp
        x.update(
            {
                key + "/health": 2 * hp - 1,
                key + "/heal": min(missing / 0.3, 1),
                key + "/last": float(row["floor"] == 49),
                key + "/late": (row["floor"] - 43) / 6,
                key + "/ruby": float(row["ruby_key"]),
            }
        )
    elif kind == "relic":
        x[key + "/energy"] = 0.5 * (row["energy_master"] - 4)
        x[key + "/size"] = (row["deck_size"] - 28) / 16
    elif kind == "reward":
        if name:
            x["upgraded"] = float(upgraded)
            x["duplicate"] = float(name in row["deck"])
            x[key + "/energy"] = 0.3 * (row["energy_master"] - 4)
        else:
            x["skip/late"] = (row["floor"] - 41) / 8
            x["skip/health"] = hp - 0.5
            x["skip/size"] = (row["deck_size"] - 28) / 12
    else:
        raise ValueError("Unknown Act 3 offer")
    return x


def choose(row, rule):
    w = rule["weights"]
    if rule.get("deck_context"):
        options = design(row)
    else:
        options = [features(row, n, u) for n, u in zip(row["names"], row["up"], strict=True)]
    scores = [sum(w.get(key, 0.0) * v for key, v in x.items()) for x in options]
    if len(scores) < 2:
        return None
    a, b = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
    return a if scores[a] - scores[b] > rule["margin"] else None


class Offers:
    def __init__(self, schema, scalars):
        self.view = DeckView(schema)
        self.s = scalars
        self.kinds = {
            schema.code("decision_kind", code): name
            for code, name in (
                ("CARD_REWARD", "reward"),
                ("BOSS_RELIC", "relic"),
                ("CAMPFIRE", "fire"),
            )
        }
        self.deck = schema.code("loc", "DECK")
        self.bowl = schema.code("option_kind", "SINGING_BOWL")
        self.relic = schema.code("option_kind", "BOSS_RELIC")
        self.fire = schema.code("option_kind", "CAMPFIRE")
        self.up = schema.col("cards", "upgrades")

    def describe(self, obs, i, legal):
        st = obs["scalars"][i]
        s = self.s
        kind = self.kinds.get(st[s.decision_kind])
        floor = int(st[s.floor])
        if kind is None or not 34 <= floor <= 49:
            return None
        if kind == "fire" and floor == 49 and not st[s.ruby_key]:
            return None  # Leave the mandatory recall to KeyGuard.
        cards = obs["cards"][i]
        moves = []
        skip = bowl = None
        for a in legal:
            j = SOURCE[a]
            if VERB[a] == "SKIP":
                skip = a
            elif kind == "reward" and VERB[a] == "SELECT_CARD":
                moves.append((a, CARDS[cards[j, 0]], int(cards[j, self.up] > 0)))
            elif VERB[a] == "CHOOSE_OPTION":
                code, item = obs["options"][i, j, :2]
                if kind == "reward" and code == self.bowl:
                    bowl = a
                elif kind == "relic" and code == self.relic:
                    moves.append((a, RELICS[item], 0))
                elif kind == "fire" and code == self.fire and OPTIONS[item] in FIRES:
                    moves.append((a, OPTIONS[item], 0))
        if kind != "fire" and (skip is not None or bowl is not None):
            moves.append((bowl if bowl is not None else skip, "", 0))
        if len(moves) < 2:
            return None
        row = {
            k: int(st[getattr(s, k)])
            for k in ("hp", "max_hp", "floor", "deck_size", "energy_master", "ruby_key")
        }
        row.update(
            kind=kind,
            deck=[CARDS[c[0]] for c in cards[cards[:, 1] == self.deck]],
            names=[n for _, n, _ in moves],
            up=[u for _, _, u in moves],
        )
        return [int(a) for a, _, _ in moves], row

    def move(self, obs, i, legal, rules):
        offer = self.describe(obs, i, legal)
        if offer is not None:
            moves, row = offer
            if row["kind"] in rules:
                rule = rules[row["kind"]]
                if rule.get("deck_context") or "preserve" in rules or rule.get("require_healing"):
                    row.update(self.view.describe(obs, i))
                if "preserve" in rules and preserve(row, rules["preserve"]):
                    return None
                if "rest_below" in rule and (
                    row["floor"] == 49
                    or row["hp"] >= rule["rest_below"] * row["max_hp"]
                    or "RestOption" not in row["names"]
                    or (rule.get("require_healing") and "Mark of the Bloom" in row["relics"])
                ):
                    return None
                k = choose(row, rule)
                if k is not None and rule.get("first_copy") and row["names"][k] in row["deck"]:
                    return None
                if "rest_below" in rule and k is not None and row["names"][k] != "RestOption":
                    return None
                if k is not None:
                    return moves[k]
        return None
