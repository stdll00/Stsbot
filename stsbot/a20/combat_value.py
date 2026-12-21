"""Silent's public turn-start features for boss and endgame encounters."""

import numpy as np
import torch
from sts_env import vocab_names
from torch import nn

from .forecast import FightFeatures


class TurnFeatures(FightFeatures):
    def __init__(self, schema):
        super().__init__(schema)
        vocab = vocab_names()
        self.potions = len(vocab["potion"]) + 1
        self.relics = len(vocab["relic"]) + 1
        self.relic = schema.col("relics", "relic_id")
        self.draw = schema.code("loc", "DRAW")
        self.discard = schema.code("loc", "DISCARD")

    def __call__(self, obs, rows):
        common = super().__call__(obs, rows)
        scalars = obs["scalars"][rows]
        cards = obs["cards"][rows]
        s, c = self.s, self.c
        floor = scalars[:, s["floor"]]
        hp = scalars[:, s["hp"]]
        stats = np.column_stack(
            [
                *(floor == f for f in (50, 51, 55, 56)),
                scalars[:, s["max_hp"]] / 80,
                scalars[:, s["energy_master"]] / 4,
                (hp - scalars[:, s["incoming_max"]]) / 40,
            ]
        ).astype(np.float32)

        def bag(ids, width, weights=None):
            i, j = np.nonzero(ids)
            values = np.zeros((len(rows), width), dtype=np.float32)
            np.add.at(values, (i, ids[i, j]), 1 if weights is None else weights[i, j])
            return values

        # Only multiplicities are visible, never the positions of cards in the draw pile.
        loc = cards[:, :, c["loc"]]
        ids = cards[:, :, c["card_id"]]
        strength = cards[:, :, c["count"]].clip(1) * (1 + 0.4 * cards[:, :, c["upgrades"]])
        return np.concatenate(
            [
                common,
                stats,
                bag(obs["potions"][rows, :, self.potion], self.potions),
                bag(obs["relics"][rows, :, self.relic], self.relics),
                bag(ids * (loc == self.hand), self.cards, strength),
                bag(ids * (loc == self.draw), self.cards, strength),
                bag(ids * (loc == self.discard), self.cards, strength),
            ],
            axis=1,
        )


class TurnValue(nn.Module):
    """Fight win probability, surviving HP, and a checkpoint-specific third target.

    The endgame model predicts clearing both fights. The Act 2 model predicts
    the fraction of the boss's HP depleted by the end of this fight.
    """

    def __init__(self, columns):
        super().__init__()
        self.register_buffer("columns", torch.as_tensor(columns, dtype=torch.long))
        self.net = nn.Sequential(
            nn.Linear(len(columns), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.net(x.index_select(1, self.columns))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = cls(z["columns"])
            model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
            return model.eval()
