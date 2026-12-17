"""Additional public features used by the three search-trained policies."""

import numpy as np
from sts_env import vocab_names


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
