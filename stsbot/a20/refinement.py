"""Independent residual actors on top of the search-distilled character policies."""

import numpy as np
import torch
from sts_env import layout, vocab_names
from torch import nn

from .forecast import FightFeatures
from .student import OFFSETS, VOCABS, Encoder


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


class RichEncoder(Encoder):
    """Add deck, monster, power and equipment context without revealing future draws."""

    def __init__(self, schema, character, tactical):
        super().__init__(schema, character, tactical)
        self.encounter = EncounterFeatures(schema)

    def __call__(self, obs):
        x = super().__call__(obs)
        state = np.concatenate((x.state.numpy(), self.encounter(obs)), 1)
        return x._replace(state=torch.from_numpy(state))


class Draft(nn.Module):
    """Learn when to skip a card and which offers justify a larger deck."""

    def __init__(self):
        super().__init__()
        # Row zero is SKIP. Each row has an intercept and a deck-size slope.
        self.preferences = nn.Parameter(torch.zeros(VOCABS[1], 2))
        self.register_buffer("scale", torch.tensor(0.21))

    def forward(self, x, scores):
        # Encoder numeric feature 13 is deck size / 20. The 27 numeric
        # features are followed by the decision-kind one-hot (10 = CARD_REWARD).
        screen = x.state[:, 27 + 10].bool()
        verb = x.ids[:, :, 0]
        take = verb == layout.VERBS.index("SELECT_CARD")
        skip = verb == layout.VERBS.index("SKIP")
        card = (x.ids[:, :, 1] - int(OFFSETS[1])).clamp_min(0)
        row = self.preferences[torch.where(take, card, 0)]
        size = ((x.state[:, 13:14] - 0.75) * 4).clamp(-1, 2)
        bonus = 6 * (row[:, :, 0] + row[:, :, 1] * size)
        adjusted = self.scale * scores + bonus * (take | skip)
        return torch.where(screen[:, None], adjusted, scores)


class Refinement(nn.Module):
    """Train a correction to the original scores and an independent value estimate."""

    def __init__(self, states, moves):
        super().__init__()
        self.states = states
        self.draft = None
        self.emb = nn.Embedding(sum(VOCABS), 16)
        self.options = nn.Sequential(
            nn.Linear(moves + 16 * len(VOCABS) + 64, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
        )
        self.common = nn.Sequential(nn.Linear(states, 256), nn.LayerNorm(256), nn.SiLU())
        self.actor = nn.Sequential(
            nn.Linear(256 + 64 + 128, 256), nn.SiLU(), nn.Linear(256, 128), nn.LayerNorm(128)
        )
        self.delta = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1, bias=False),
        )
        self.value = nn.Sequential(
            nn.Linear(256 + 128, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        nn.init.zeros_(self.delta[-1].weight)

    def forward(self, x, logits, choices, context, legal):
        # The frozen model can have very large margins for rarely attempted moves.
        # Allow exploration without changing its initial greedy choices.
        base = logits.float().masked_fill(~legal, -1e9)
        prior = (0.70 * (base - base.amax(1, keepdim=True))).clamp(min=-8)
        move = self.options(torch.cat((x.moves, self.emb(x.ids).flatten(2), choices / 10), 2))
        pooled = (move * legal.unsqueeze(2)).sum(1) / legal.sum(1, keepdim=True)
        global_state = self.common(x.state)
        state = self.actor(torch.cat((global_state, context / 10, pooled), 1))[:, None]
        change = self.delta(torch.cat((move, move * state), 2)).squeeze(-1)
        value = self.value(torch.cat((global_state, pooled), 1)).squeeze(-1)
        scores = prior + change.float()
        if self.draft is not None:
            scores = self.draft(x, scores)
        return scores.masked_fill(~legal, -1e9), value.float()
