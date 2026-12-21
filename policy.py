import numpy as np
from types import SimpleNamespace
DEFAULT = 'ironclad'
TABLES = ['mask', 'scalars', 'cards', 'cards_b', 'hand_dmg', 'potions', 'options', 'paths', 'monsters', 'powers', 'orbs']
VOCABS = (9, 512, 128, 64, 16, 256, 16)
OFFSETS = np.cumsum((0, *VOCABS[:-1]))
LAYOUT = {}
LAYOUT['verb'] = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8])
LAYOUT['src_table'] = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
LAYOUT['src_row'] = np.array([-1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])
LAYOUT['tgt_row'] = np.array([-1, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])
PLAY_BASE = 1
USE_POTION_BASE = 71
FREE_KILL_WORD_BITS = 28
ACTION_COUNT = 256
def free_kill_mask(plays: np.ndarray) -> np.ndarray:
    """The free-kill set as a boolean mask over the action slots, ``(..., ACTION_COUNT)``, from the
    packed words ``plays`` (``(..., 3)``: ``scalars[..., 53:56]``, ``free_kill_plays_0..2``). PLAY
    slot ``s`` is bit ``(s - 1) % 28`` of word ``(s - 1) // 28``; every other slot is False."""
    plays = np.asarray(plays, dtype=np.int64)
    k = np.arange(USE_POTION_BASE - PLAY_BASE)
    bits = (plays[..., k // FREE_KILL_WORD_BITS] >> (k % FREE_KILL_WORD_BITS)) & 1
    out = np.zeros(plays.shape[:-1] + (ACTION_COUNT,), dtype=bool)
    out[..., PLAY_BASE:USE_POTION_BASE] = bits.astype(bool)
    return out

layout = SimpleNamespace(VERBS=('END_TURN', 'PLAY', 'USE_POTION', 'DISCARD_POTION', 'SELECT_CARD', 'CHOOSE_OPTION', 'CONFIRM', 'SKIP', 'RESERVED'), free_kill_mask=free_kill_mask)
class TacticalFeatures:
    def __init__(self, schema, character):
        self.character = character
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.c = {c.name: c.offset for c in schema["cards"].columns}
        self.path = {c.name: c.offset for c in schema["paths"].columns}
        self.hand = schema.code("loc", "HAND")
        self.deck = schema.code("loc", "DECK")
        self.calm = schema.code("stance", "CALM")
        self.wrath = schema.code("stance", "WRATH")
        vocab = vocab_names()
        self.frost = vocab["orb"].index("Frost") + 1
        self.lightning = vocab["orb"].index("Lightning") + 1
        self.power = {name: i + 1 for i, name in enumerate(vocab["power"])}
        self.cards = {name: i + 1 for i, name in enumerate(vocab["card"])}

    def __call__(self, obs, row, card, target, path):
        s, c = self.s, self.c
        states, cards = obs["scalars"], obs["cards"]
        deck = (cards[:, :, c["loc"]] == self.deck) * cards[:, :, c["count"]]
        in_hand = cards[:, :, c["loc"]] == self.hand
        ids = cards[:, :, c["card_id"]]
        chosen = card[c["card_id"]]
        hp = states[row, s["hp"]]
        incoming = states[row, s["incoming_max"]]
        block = states[row, s["block"]]

        def has(*names):
            return np.isin(chosen, [self.cards[n] for n in names])

        def count(where, *names):
            matches = np.isin(ids, [self.cards[n] for n in names])
            return (matches * where).sum(1)[row]

        def power(name):
            powers = obs["powers"]
            result = np.zeros((len(cards), 7), np.float32)
            batch, pos = np.nonzero(powers[:, :, 1] == self.power[name])
            result[batch, powers[batch, pos, 0]] = powers[batch, pos, 2]
            return result

        def deck_count(attr):
            return ((cards[:, :, c[attr]] > 0) * deck).sum(1)[row]

        features = [
            deck_count("base_damage") / 10,
            deck_count("base_block") / 10,
            deck_count("upgrades") / 5,
            path[self.path["rest_elite_min"]],
            path[self.path["end_elite_min"]],
            path[self.path["end_monster_max"]] / 10,
            (incoming - block) / np.maximum(hp, 1),
        ]
        if self.character == "defect":
            orbs = obs["orbs"]
            first = orbs[row, 0, 0]
            frost = orbs[:, :, 0] == self.frost
            lightning = orbs[:, :, 0] == self.lightning
            defense = (frost * orbs[:, :, 1]).sum(1)[row]
            evokes = has("Dualcast") * 2 * orbs[row, 0, 2]
            cold = ("Glacier", "Cold Snap", "Chill", "Coolheaded", "Rainbow")
            features.extend(
                [
                    defense / 10,
                    (lightning * orbs[:, :, 1]).sum(1)[row] / 10,
                    (incoming - block - defense).clip(0) / 10,
                    (first == self.frost) * evokes / 10,
                    (first == self.lightning) * evokes / 10,
                    count(deck, *cold) / 3,
                    has(*cold),
                    has("Zap", "Ball Lightning", "Electrodynamics", "Rainbow"),
                    has("Defragment", "Biased Cognition", "Consume"),
                ]
            )
        elif self.character == "watcher":
            stance = states[row, s["stance"]]
            entering = has("Eruption", "Crescendo", "Tantrum", "Indignation")
            calm = ("Vigilance", "InnerPeace", "Calm")
            exits = (*calm, "EmptyFist", "EmptyBody", "EmptyMind")
            features.extend(
                [
                    entering,
                    has(*calm),
                    has(*exits),
                    has(*exits) & (stance == self.wrath),
                    entering & (stance == self.calm),
                    count(in_hand, *exits),
                    count(in_hand, "Miracle"),
                    entering * (stance != self.wrath) * np.maximum(2 * incoming - block, 0) / 20,
                    has("Miracle") * (states[row, s["energy"]] == 0),
                ]
            )
        elif self.character == "silent":
            discard = ("Survivor", "Dagger Throw", "Acrobatics", "Prepared", "Calculated Gamble")
            payoff = ("Reflex", "Tactician", "Underhanded Strike")
            for name in ("Poison", "Weakened", "Artifact"):
                features.append(np.where(target >= 0, power(name)[row, target + 1], 0) / 3)
            features.extend(
                [
                    has(*discard),
                    has(*payoff),
                    count(in_hand, *payoff),
                    count(in_hand, *discard),
                    count(deck, *discard) / 3,
                    has("Acrobatics", "Backflip", "Dagger Throw", "Quick Slash", "Prepared"),
                    has("Neutralize", "Leg Sweep", "Sucker Punch", "Crippling Poison"),
                ]
            )
        return np.stack(features, axis=1)

class FightFeatures:
    tables = ("scalars", "monsters", "powers", "orbs", "cards", "potions")

    def __init__(self, schema):
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.m = {c.name: c.offset for c in schema["monsters"].columns}
        self.c = {c.name: c.offset for c in schema["cards"].columns}
        self.p = {c.name: c.offset for c in schema["powers"].columns}
        self.o = {c.name: c.offset for c in schema["orbs"].columns}
        self.hand = schema.code("loc", "HAND")
        self.deck = schema.code("loc", "DECK")
        self.stances = np.eye(len(schema.enums["stance"]), dtype=np.float32)
        vocab = vocab_names()
        self.powers = len(vocab["power"]) + 1
        self.enemies = len(vocab["monster"]) + 1
        self.orbs = len(vocab["orb"]) + 1
        self.cards = len(vocab["card"]) + 1
        self.potion = schema.col("potions", "potion_id")

    def __call__(self, obs, rows):
        state, monsters, powers, orbs, cards, potions = (obs[name][rows] for name in self.tables)
        s, m, c, p, o = self.s, self.m, self.c, self.p, self.o
        hp = monsters[:, :, m["hp"]].astype(np.float32)
        hand = cards[:, :, c["loc"]] == self.hand
        deck = (cards[:, :, c["loc"]] == self.deck) * cards[:, :, c["count"]]
        incoming = state[:, s["incoming_max"]].astype(np.float32)
        block = state[:, s["block"]]
        defense = (hand * cards[:, :, c["block"]].clip(0)).sum(1)
        damage = (hand * cards[:, :, c["damage"]].clip(0)).sum(1)
        stats = np.stack(
            [
                state[:, s["act"]] / 4,
                state[:, s["turn"]] / 6,
                state[:, s["hp"]] / 80,
                block / 12,
                state[:, s["energy"]] / 3,
                state[:, s["hand_size"]] / 5,
                state[:, s["draw_size"]] / 10,
                state[:, s["discard_size"]] / 10,
                state[:, s["deck_size"]] / 20,
                (potions[:, :, self.potion] > 0).sum(1) / 2,
                incoming / 15,
                state[:, s["incoming_next_exp"]] / 15,
                (incoming - block - defense).clip(0) / 10,
                damage / 20,
                defense / 15,
                hp.sum(1) / 80,
                hp.max(1) / 80,
                (hp > 0).sum(1),
                (hp.sum(1) - damage).clip(0) / 50,
                monsters[:, :, m["block"]].sum(1) / 20,
                (deck * cards[:, :, c["upgrades"]]).sum(1) / 5,
            ],
            axis=1,
        )

        def bag(ids, values, width):
            # Monsters, statuses, and the master deck have no meaningful row order.
            batch, slot = np.nonzero(ids)
            result = np.zeros((len(state), width), dtype=np.float32)
            np.add.at(result, (batch, ids[batch, slot]), values[batch, slot])
            return result

        side = (powers[:, :, p["owner"]] > 0) * self.powers
        amounts = powers[:, :, p["amount"]].astype(np.float32)
        orb_ids = orbs[:, :, o["orb_id"]]
        features = np.concatenate(
            [
                stats,
                self.stances[state[:, s["stance"]]],
                bag(monsters[:, :, m["monster_id"]], 1 + hp / 100, self.enemies),
                bag(
                    powers[:, :, p["power_id"]] + side,
                    np.sign(amounts) * np.sqrt(abs(amounts)),
                    2 * self.powers,
                ),
                bag(orb_ids, orbs[:, :, o["passive"]] / 4, self.orbs),
                bag(orb_ids, orbs[:, :, o["evoke"]] / 10, self.orbs),
                bag(cards[:, :, c["card_id"]] * (deck > 0), deck, self.cards),
            ],
            axis=1,
        )
        return features.astype(np.float32).clip(-5, 5)

class EncounterFeatures:
    """Shared NumPy context for the Torch and browser refinement heads."""

    def __init__(self, schema):
        self.fight = FightFeatures(schema)
        self.relic_id = schema.col("relics", "relic_id")
        names = vocab_names()
        self.sizes = [len(names[k]) + 1 for k in ("relic", "potion", "event", "card")]

    def __call__(self, obs):
        cards = obs["cards"]
        inventory = np.zeros((len(cards), sum(self.sizes)), dtype=np.float32)
        hand = cards[:, :, self.fight.c["loc"]] == self.fight.hand
        start = 0
        for size, ids in zip(
            self.sizes,
            (
                obs["relics"][:, :, self.relic_id],
                obs["potions"][:, :, self.fight.potion],
                obs["scalars"][:, self.fight.s["event_id"], None],
                cards[:, :, self.fight.c["card_id"]] * hand,
            ),
            strict=True,
        ):
            rows, slots = np.nonzero(ids)
            np.add.at(inventory, (rows, start + ids[rows, slots]), 1)
            start += size
        return np.concatenate((self.fight(obs, slice(None)), inventory), 1)

class KeyGuard:
    def __init__(self, schema):
        self.schema = schema
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.choices = {
            k: schema.code("decision_kind", k)
            for k in ("MAP", "COMBAT_TURN", "COMBAT_REWARD", "CAMPFIRE")
        }
        self.emerald = schema.code("room_symbol", "EMERALD")
        self.symbol = schema.col("paths", "symbol")
        self.green = schema.col("paths", "green_key")
        self.smoke = vocab_names()["potion"].index("SmokeBomb") + 1
        self.recall = vocab_names()["campfire_option"].index("RecallOption") + 1
        self.sapphire = REWARDS.index("SAPPHIRE_KEY")
        self.potion_id = schema.col("potions", "potion_id")

    def restrict(self, obs, action):
        """Return a reason and a new legal mask only if the selected action forfeits a key."""
        state = obs["scalars"]
        s = self.s
        if state[s["act"]] != 3:
            return None
        kind = state[s["decision_kind"]]
        floor = state[s["floor"]]
        verb = VERB[action]
        if kind == self.choices["COMBAT_TURN"]:
            # room_kind is ELITE even at a burning elite. The underfoot map
            # symbol distinguishes it from a regular elite.
            if (
                state[s["emerald_key"]]
                or verb != "USE_POTION"
                or obs["paths"][0, self.symbol] != self.emerald
                or obs["potions"][SOURCE[action], self.potion_id] != self.smoke
            ):
                return None
            keep = obs["mask"].copy()
            for a in np.flatnonzero(keep):
                if (
                    VERB[a] == "USE_POTION"
                    and obs["potions"][SOURCE[a], self.potion_id] == self.smoke
                ):
                    keep[a] = 0
            return ("smoke", keep) if keep.any() else None
        if kind == self.choices["MAP"] and not state[s["emerald_key"]] and verb == "CHOOSE_OPTION":
            reason = "route"
            # 1 means reachable with available flights, 2 means unreachable.
            if obs["paths"][SOURCE[action] + 1, self.green] != 2:
                return None
            options = [
                a
                for a in np.flatnonzero(obs["mask"])
                if VERB[a] == "CHOOSE_OPTION" and obs["paths"][SOURCE[a] + 1, self.green] == 1
            ]
        elif (
            kind == self.choices["CAMPFIRE"]
            and floor >= 49
            and not state[s["ruby_key"]]
            and verb == "CHOOSE_OPTION"
        ):
            reason = "ruby"
            options = self._offers(obs, "CAMPFIRE", self.recall)
        elif (
            kind == self.choices["COMBAT_REWARD"]
            and floor >= 43
            and not state[s["sapphire_key"]]
            and verb in ("CONFIRM", "CHOOSE_OPTION")
        ):
            if verb == "CHOOSE_OPTION" and REWARDS[obs["options"][SOURCE[action], 1]] != "RELIC":
                return None
            reason = "sapphire"
            options = self._offers(obs, "REWARD", self.sapphire)
        else:
            return None
        if not options or action in options:
            return None
        keep = np.zeros_like(obs["mask"])
        keep[options] = 1
        return reason, keep

    def _offers(self, obs, kind, content):
        code = self.schema.code("option_kind", kind)
        return [
            a
            for a in np.flatnonzero(obs["mask"])
            if VERB[a] == "CHOOSE_OPTION"
            and tuple(obs["options"][SOURCE[a], :2]) == (code, content)
        ]

    def choose(self, obs, screen, policy):
        action = policy(obs, screen)
        change = self.restrict(obs, action)
        if change is None:
            return action
        return policy(dict(obs, mask=change[1]), screen)

    def candidates(self, obs):
        """Only screens where a legal action could still forfeit a key."""
        raw = obs["scalars"]
        s = self.s
        kind, floor = raw[:, s["decision_kind"]], raw[:, s["floor"]]
        green = raw[:, s["emerald_key"]] == 0
        return (raw[:, s["act"]] == 3) & (
            (green & (kind == self.choices["MAP"]))
            | (
                green
                & (kind == self.choices["COMBAT_TURN"])
                & (obs["paths"][:, 0, self.symbol] == self.emerald)
                & (obs["potions"][:, :, self.potion_id] == self.smoke).any(1)
            )
            | ((kind == self.choices["CAMPFIRE"]) & (floor >= 49) & (raw[:, s["ruby_key"]] == 0))
            | (
                (kind == self.choices["COMBAT_REWARD"])
                & (floor >= 43)
                & (raw[:, s["sapphire_key"]] == 0)
            )
        )

    def training_view(self, obs):
        """Mask unsafe choices before PPO samples or records a log probability."""
        mask = None
        for i in np.flatnonzero(self.candidates(obs)):
            row = {k: v[i] for k, v in obs.items()}
            for action in np.flatnonzero(row["mask"]):
                if self.restrict(row, action) is not None:
                    if mask is None:
                        mask = obs["mask"].copy()
                    mask[i, action] = 0
        if mask is None:
            return obs
        if not mask.any(1).all():
            raise ValueError("Key constraints removed all legal choices")
        return dict(obs, mask=mask)

    def correct(self, obs, active, moves, infer):
        """Re-score only the affected slots, exactly as in single-game play."""
        retry, masks = [], []
        for i in np.flatnonzero(active & self.candidates(obs)):
            change = self.restrict({k: v[i] for k, v in obs.items()}, moves[i])
            if change:
                retry.append(i)
                masks.append(change[1])
        if retry:
            subset = {k: v[retry] for k, v in obs.items()}
            subset["mask"] = np.stack(masks)
            moves[retry] = infer(subset)

class Encoder:
    """Use only the public, pre-decision observation. Rows in paths follow map option order."""

    def __init__(self, schema, character=DEFAULT, tactical=False):
        self.extra = TacticalFeatures(schema, character) if tactical else None
        self.character = character
        self.stances = np.eye(len(schema.enums["stance"]), dtype=np.float32)
        self.orbs_onehot = np.eye(len(vocab_names()["orb"]) + 1, dtype=np.float32)
        self.power_ids = {name: idx + 1 for idx, name in enumerate(vocab_names()["power"])}
        for name in TABLES:
            fields = {c.name: c.offset for c in schema[name].columns}
            setattr(self, name, SimpleNamespace(**fields))
        self.screen = np.eye(len(schema.enums["decision_kind"]), dtype=np.float32)
        self.purpose = np.eye(len(schema.enums["select_purpose"]), dtype=np.float32)
        self.room = np.eye(len(schema.enums["room_symbol"]), dtype=np.float32)
        self.vulnerable = vocab_names()["power"].index("Vulnerable") + 1
        self.map_option = schema.enums["option_kind"].index("MAP")

    def class_features(self, obs):
        s = obs["scalars"]
        powers = obs["powers"]

        def amounts(name, player=True):
            active = (powers[:, :, self.powers.power_id] == self.power_ids[name]) & (
                (powers[:, :, self.powers.owner] == 0) == player
            )
            return (powers[:, :, self.powers.amount] * active).sum(1) / 10

        if self.character == "silent":
            return np.stack(
                [
                    amounts("Dexterity"),
                    amounts("Accuracy"),
                    amounts("Poison", False),
                    s[:, self.scalars.discarded_this_turn] / 5,
                ],
                1,
            )
        if self.character == "defect":
            orbs = obs["orbs"]
            return np.concatenate(
                [
                    amounts("Focus")[:, None],
                    self.orbs_onehot[orbs[:, :, self.orbs.orb_id]].reshape(len(s), -1),
                    orbs[:, :, self.orbs.passive] / 10,
                    orbs[:, :, self.orbs.evoke] / 10,
                ],
                1,
            )
        if self.character == "watcher":
            return np.concatenate(
                [self.stances[s[:, self.scalars.stance]], amounts("Mantra")[:, None]], 1
            )
        return np.empty((len(s), 0), dtype=np.float32)

    def __call__(self, obs):
        row, action = np.nonzero(obs["mask"])
        n = len(obs["mask"])
        count = np.bincount(row, minlength=n)
        if not count.all():
            raise ValueError("A nonterminal state has no legal action")
        width = count.max()
        col = np.arange(len(row)) - (count.cumsum() - count)[row]
        actions = np.full((n, width), -1, dtype=np.int64)
        actions[row, col] = action

        s, c, m = self.scalars, self.cards, self.monsters
        raw = obs["scalars"]
        state = raw.astype(np.float32).T
        hp = state[s.hp]
        gap = np.maximum(state[s.incoming_max] - state[s.block], 0)
        monsters = obs["monsters"].astype(np.float32)
        threat = np.maximum(monsters[:, :, m.intent_dmg], 0) * monsters[:, :, m.intent_hits]
        powers = obs["powers"]
        is_vulnerable = powers[:, :, self.powers.power_id] == self.vulnerable
        affected = np.zeros((n, 7), dtype=np.float32)
        rows, status = np.nonzero(is_vulnerable)
        affected[rows, powers[rows, status, self.powers.owner]] = powers[
            rows, status, self.powers.amount
        ]
        damage = obs["hand_dmg"].astype(np.float32).clip(0)
        numeric = np.stack(
            [
                state[s.act] / 4,
                state[s.floor] / 57,
                hp / 80,
                hp / state[s.max_hp].clip(1),
                state[s.block] / 20,
                state[s.energy] / 3,
                state[s.turn] / 6,
                state[s.cards_played_this_turn] / 5,
                state[s.hand_size] / 5,
                state[s.draw_size] / 10,
                state[s.discard_size] / 10,
                state[s.select_picked] / 3,
                state[s.gold] / 200,
                state[s.deck_size] / 20,
                state[s.ruby_key],
                state[s.emerald_key],
                state[s.sapphire_key],
                state[s.incoming_max] / 20,
                state[s.incoming_next_exp] / 20,
                gap / 10,
                gap > 0,
                gap >= hp,
                monsters[:, :, m.hp].sum(1) / 80,
                (monsters[:, :, m.hp] > 0).sum(1) / 3,
                affected[:, 0] / 3,
                damage.max(2).sum(1) / 30,
                (obs["potions"][:, :, self.potions.potion_id] > 0).sum(1) / 2,
            ],
            axis=1,
        )
        globals_ = np.concatenate(
            [
                numeric.clip(-4, 4).astype(np.float32),
                self.screen[raw[:, s.decision_kind]],
                self.purpose[raw[:, s.select_purpose]],
                self.room[raw[:, s.room_kind]],
                self.class_features(obs).astype(np.float32).clip(-4, 4),
            ],
            axis=1,
        )
        source = LAYOUT["src_table"][action]
        idx = LAYOUT["src_row"][action]
        target = LAYOUT["tgt_row"][action]
        verb = LAYOUT["verb"][action]

        def gather(table, valid, indices):
            data = obs[table][row, np.where(valid, indices, 0)].astype(np.float32)
            data[~valid] = 0
            return data.T

        card = gather("cards", source == 1, idx)
        flags = gather("cards_b", source == 1, idx)
        potion = gather("potions", source == 2, idx)
        option = gather("options", source == 3, idx)
        enemy = gather("monsters", target >= 0, target)
        kind = option[self.options.kind]
        is_map = kind == self.map_option
        path = gather("paths", is_map, idx + 1)
        room = np.where(is_map, option[self.options.p2], 0)
        categorical = np.stack(
            [
                verb,
                card[c.card_id],
                enemy[m.monster_id],
                potion[self.potions.potion_id],
                kind,
                option[self.options.content_id],
                room,
            ],
            axis=1,
        ).astype(np.int64)
        if (categorical < 0).any() or (categorical >= VOCABS).any():
            raise ValueError("Unexpected action vocabulary, check engine version")
        ids = np.zeros((n, width, len(VOCABS)), dtype=np.int64)
        ids[row, col] = categorical + OFFSETS

        play = (verb == layout.VERBS.index("PLAY")) & (target >= 0)
        hit = np.where(play, damage[row, np.where(play, idx, 0), target], 0)
        health = enemy[m.hp] + enemy[m.block]
        block = card[c.block].clip(0)
        cost = card[c.cost_for_turn]
        incoming = gap[row]
        free = layout.free_kill_mask(raw[:, s.free_kill_plays_0 : s.free_kill_plays_2 + 1])
        p = self.paths
        features = np.stack(
            [
                free[row, action],
                cost / 3,
                cost == 0,
                card[c.upgrades],
                card[c.base_damage] / 10,
                card[c.damage] / 10,
                card[c.base_block] / 10,
                block / 10,
                card[c.magic] / 5,
                card[c.price] / 100,
                flags[self.cards_b.exhaust],
                flags[self.cards_b.ethereal],
                np.minimum(block, incoming) / 10,
                (block > 0) & (incoming == 0),
                hit / 10,
                hit / cost.clip(1) / 10,
                (hit >= health) & (hit > 0),
                (health - hit).clip(0) / 30,
                enemy[m.hp] / 40,
                enemy[m.hp] / enemy[m.max_hp].clip(1),
                enemy[m.block] / 10,
                np.where(target >= 0, affected[row, target + 1], 0) / 3,
                np.where(target >= 0, damage.sum(1)[row, target] >= health, False),
                enemy[m.minion],
                np.where(target >= 0, threat[row, target], 0) / 10,
                potion[self.potions.potency] / 10,
                option[self.options.p0] / 10,
                option[self.options.p1] / 10,
                option[self.options.p2] / 10,
                option[self.options.p3],
                path[p.green_key],
                path[p.end_elite_max] / 3,
                path[p.end_rest_max] / 3,
                path[p.next_shop_min] / 5,
                path[p.next_rest_min] / 5,
                path[p.next_elite_min] / 5,
            ],
            axis=1,
        )
        if self.extra:
            extra = self.extra(obs, row, card, target, path)
            features = np.concatenate([features, extra], axis=1)
        moves = np.zeros((n, width, features.shape[1]), dtype=np.float32)
        moves[row, col] = features.clip(-4, 4)
        return globals_, moves, ids, actions

# Appended to the shared student encoder by seed_pages.bundle_students.
# Each call has one state, and all choices are legal (no batch padding).
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "Encoder" not in globals():
    from stsbot.a20.keys import KeyGuard
    from stsbot.a20.refinement import EncounterFeatures
    from stsbot.a20.student import LAYOUT, OFFSETS, TABLES, Encoder, layout


def load_policy(meta, hero, directory=".", *, previous=False):
    global vocab_names, VERB, SOURCE, REWARDS

    VERB = np.asarray(layout.VERBS)[LAYOUT["verb"]]
    SOURCE = LAYOUT["src_row"]
    REWARDS = meta["v"]["reward_type"]

    def vocab_names():
        return {name: values[1:] for name, values in meta["v"].items()}

    class Schema:
        enums = meta["enums"]

        def code(self, table, name):
            return self.enums[table].index(name)

        def col(self, table, name):
            return meta["columns"][table].index(name)

        def __getitem__(self, table):
            fields = meta["columns"][table]
            return SimpleNamespace(
                columns=[SimpleNamespace(name=k, offset=i) for i, k in enumerate(fields)]
            )

    schema = Schema()
    filename = hero + ("-previous.npz" if previous else ".npz")
    with np.load(Path(directory) / filename) as data:
        if str(data["character"]) != hero or "guide_options" in data:
            raise ValueError("Unexpected policy")
        encoder = Encoder(schema, hero, tactical=bool(data.get("tactical", False)))
        # Avoid decompressing the critic and the roll-out model in the browser.
        params = {
            k: data[k]
            for k in data.files
            if not k.startswith(("critic.", "forecast.")) and ".value." not in k
        }
    late = params.get("endgame_floor")
    if (late is None) != ("refine_states" not in params):
        raise ValueError("Expected both refinement heads or neither")
    if late is not None:
        encoder_tables = (*TABLES, "relics")
        extra = EncounterFeatures(schema)
        guard = KeyGuard(schema)
        reward = schema.code("decision_kind", "CARD_REWARD")
        take, skip = map(layout.VERBS.index, ("SELECT_CARD", "SKIP"))
    else:
        encoder_tables = TABLES

    def linear(x, key):
        return x @ params[key + ".weight"].T + params.get(key + ".bias", 0)

    def norm(x, key):
        centered = x - x.mean(axis=-1, keepdims=True)
        std = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
        return centered / std * params[key + ".weight"] + params[key + ".bias"]

    def silu(x):
        return x / (1 + np.exp(np.minimum(-x, 80)))

    def scores(obs):
        batch = {k: obs[k][None] for k in encoder_tables}
        state, moves, ids, _ = encoder(batch)
        state, moves, ids = state[0], moves[0], ids[0]
        embedded = params["embedding.weight"][ids].reshape(len(ids), -1)
        inputs = np.concatenate((moves, embedded), axis=1)
        choices = linear(silu(linear(inputs, "move.0")), "move.2")
        combined = np.concatenate((state, choices.mean(axis=0)))
        context = linear(silu(linear(combined, "context.0")), "context.2")
        hidden = linear(silu(choices + context), "policy.1")
        logits = linear(silu(hidden), "policy.3").ravel()
        if late is None:
            return logits

        # Single-position equivalent of Refinement.forward. All rows are legal.
        s = obs["scalars"]
        head = "endgame." if s[encoder.scalars.floor] >= late else "refine."
        embedding = params[head + "emb.weight"][ids].reshape(len(ids), -1)
        inputs = np.concatenate((moves, embedding, choices / 10), axis=1)
        options = silu(linear(inputs, head + "options.0"))
        options = norm(linear(options, head + "options.2"), head + "options.3")
        rich = np.concatenate((state, extra(batch)[0]))
        common = silu(norm(linear(rich, head + "common.0"), head + "common.1"))
        actor = np.concatenate((common, context / 10, options.mean(axis=0)))
        actor = silu(linear(actor, head + "actor.0"))
        actor = norm(linear(actor, head + "actor.2"), head + "actor.3")
        delta = np.concatenate((options, options * actor), axis=1)
        delta = silu(linear(delta, head + "delta.0"))
        delta = silu(linear(delta, head + "delta.2"))
        prior = np.maximum(0.70 * (logits - logits.max()), -8)
        result = prior + linear(delta, head + "delta.4").ravel()
        prefs = params.get(head + "draft.preferences")
        if prefs is not None and s[encoder.scalars.decision_kind] == reward:
            verb = ids[:, 0]
            row = prefs[np.where(verb == take, ids[:, 1] - OFFSETS[1], 0)]
            size = np.clip((state[13] - 0.75) * 4, -1, 2)
            bonus = 6 * (row[:, 0] + row[:, 1] * size)
            result = params[head + "draft.scale"] * result + bonus * (
                (verb == take) | (verb == skip)
            )
        return result

    def predict(obs):
        values = scores(obs)
        result = {"scores": values.tolist()}
        if late is not None:
            action = np.flatnonzero(obs["mask"])[values.argmax()]
            change = guard.restrict(obs, action)
            if change:
                reason, mask = change
                allowed = scores(dict(obs, mask=mask))
                # Preserve the full ranking and all legal options for manual play.
                result["keyGuard"] = {
                    "reason": reason,
                    "action": int(np.flatnonzero(mask)[allowed.argmax()]),
                }
        return result

    return predict
