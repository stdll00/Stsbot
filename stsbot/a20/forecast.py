"""Estimate remaining fight cost at a fresh turn, using public observations only."""

import numpy as np
import torch
from sts_env import vocab_names
from torch import nn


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


class Forecast(nn.Module):
    """One regressor per character. Its output is measured in units of 10 HP."""

    def __init__(self, width, scale=0.5):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(
            nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def cost(self, features):
        return 10 * self(torch.from_numpy(features)).numpy().clip(-1, 12)
