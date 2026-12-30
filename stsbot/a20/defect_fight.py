"""Estimate remaining HP loss, potions and defeat at a public Defect turn start."""

import numpy as np
import torch
from sts_env import vocab_names
from torch import nn

from .combat_value import TurnFeatures


class FightState(TurnFeatures):
    """Combine hand, bagged piles and powers with the current attack and orb order."""

    def __init__(self, schema):
        super().__init__(schema)
        self.elite = schema.code("room_symbol", "ELITE")
        self.boss = schema.code("room_symbol", "BOSS")
        self.orb = {name: i + 1 for i, name in enumerate(vocab_names()["orb"])}
        self.dualcast = 1 + vocab_names()["card"].index("Dualcast")

    def __call__(self, obs, rows):
        core = super().__call__(obs, rows)
        st, mob, orbs, cards = (obs[k][rows] for k in ("scalars", "monsters", "orbs", "cards"))
        s, m, c = self.s, self.m, self.c
        hand = cards[:, :, c["loc"]] == self.hand
        energy = st[:, s["energy"]]
        cost = cards[:, :, c["cost_for_turn"]]
        usable = hand & (cost >= -1) & (cost <= energy[:, None])
        defense = (usable * cards[:, :, c["block"]].clip(0)).sum(1)
        damage = (usable * cards[:, :, c["damage"]].clip(0)).sum(1)
        frost = orbs[:, :, 0] == self.orb["Frost"]
        lightning = orbs[:, :, 0] == self.orb["Lightning"]
        dark = orbs[:, :, 0] == self.orb["Dark"]
        dual = (usable & (cards[:, :, c["card_id"]] == self.dualcast)).any(1)
        first = orbs[:, 0, 2] * dual * 2
        block = st[:, s["block"]] + (frost * orbs[:, :, 1]).sum(1)
        gap = st[:, s["incoming_max"]] - block
        hit = mob[:, :, m["intent_dmg"]].clip(0) * mob[:, :, m["intent_hits"]].clip(0)
        hp = mob[:, :, m["hp"]].clip(0)
        remain = hp + mob[:, :, m["block"]].clip(0)
        target = (hp > 0) & (remain <= damage[:, None])
        damage += first * (lightning[:, 0] | dark[:, 0])
        stats = np.column_stack(
            [
                st[:, s["room_kind"]] == self.elite,
                st[:, s["room_kind"]] == self.boss,
                st[:, s["turn"]] == 1,
                st[:, s["runic_dome"]],
                st[:, s["incoming_next_max"]] / 25,
                (st[:, s["max_hp"]] - st[:, s["hp"]]) / 50,
                hit.max(1) / 20,
                hit.sum(1) / 20,
                (hit > 0).sum(1),
                (target * hit).max(1) / 20,
                hp.sum(1) / 160,
                np.where(hp > 0, remain, 200).min(1) / 50,
                (remain.sum(1) - damage).clip(0) / 40,
                target.sum(1),
                usable.sum(1) / 5,
                (usable * cost.clip(0)).sum(1) / 4,
                (usable & (cost == 0)).sum(1),
                damage / 20,
                defense / 15,
                block / 15,
                gap.clip(0) / 15,
                (gap - defense - first * frost[:, 0]).clip(0) / 15,
                (gap - (target * hit).max(1)).clip(0) / 15,
                frost.sum(1),
                lightning.sum(1),
                (orbs[:, :, 0] == self.orb["Empty"]).sum(1),
                (orbs[:, :, 0] > 0).sum(1) / 3,
                first * frost[:, 0] / 15,
                first * lightning[:, 0] / 15,
                first * dark[:, 0] / 20,
                (orbs[:, :, 2] * dark).max(1) / 20,
                *(orbs[:, 0, 0] == i for i in self.orb.values()),
            ]
        )
        return np.concatenate([core, stats.astype(np.float32).clip(-6, 6)], axis=1)


class FightCost(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.register_buffer("columns", torch.as_tensor(columns, dtype=torch.long))
        self.net = nn.Sequential(
            nn.Linear(len(columns), 192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 5),
        )

    def forward(self, x):
        return self.net(x.index_select(1, self.columns))

    @torch.no_grad()
    def cost(self, x):
        lost, death, potions, _, _ = self(torch.from_numpy(x)).T
        return (20 * lost + 30 * death.sigmoid() + 5 * potions).numpy().clip(-15, 120)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(data["columns"])
            model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
        return model.eval()
