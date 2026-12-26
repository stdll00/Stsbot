"""Defect's first boss: prepare a deck and search for safe lines under pressure."""

import json
from collections import Counter
from pathlib import Path

import torch
from sts_env import vocab_names

from .combat_value import TurnFeatures, TurnValue
from .defect import DefectSearch
from .tactics import CARDS

MODELS = Path(__file__).resolve().parents[2] / "models/a20/defect"
BOSSES = ("", *vocab_names()["encounter"])
FROST = ("Glacier", "Cold Snap", "Chill", "Coolheaded")
BURST = ("Streamline", "Sunder", "Rip and Tear", "Doom and Gloom", "Gash", "Ball Lightning")


class BossDraft:
    """Score a card against skipping on this boss and on reaching Act 3."""

    def __init__(self, schema):
        self.gain = json.loads((MODELS / "act1-route.json").read_text(encoding="utf8"))
        self.deck = schema.code("loc", "DECK")
        self.boss = schema.col("scalars", "act_boss_id")
        self.size = schema.col("scalars", "deck_size")

    def scores(self, obs, i):
        state = obs["scalars"][i]
        boss = BOSSES[state[self.boss]]
        immediate = self.gain["act1"].get(boss, {})
        future = self.gain["act2"]
        scores = {name: value + future[name] for name, value in immediate.items()}
        cards = obs["cards"][i]
        deck = Counter()
        for c in cards[cards[:, 1] == self.deck]:
            deck[CARDS[c[0]]] += int(c[3])
        if deck.total() != state[self.size]:
            return scores

        # A marginal average can miss a first source of scaling or redundant
        # copies. These are deck-building priors, separate from the paired data.
        def prefer(names, minimum):
            for name in names:
                scores[name] = max(scores.get(name, 0), minimum)

        frost = sum(deck[c] for c in FROST)
        focus = deck["Defragment"] + deck["Biased Cognition"]
        if not deck["Electrodynamics"]:
            prefer(("Electrodynamics",), 0.22)
        if not deck["Echo Form"]:
            prefer(("Echo Form",), 0.17)
        prefer(("Defragment", "Biased Cognition"), 0.18 if frost else 0.13)
        if frost < 2:
            prefer(("Glacier",), 0.18)
            if focus:
                prefer(("Cold Snap", "Coolheaded", "Chill"), 0.115)
        if boss == "Hexaghost":
            # Race Inferno. Static Discharge and Weak benefit from multi-hits.
            prefer(("Ball Lightning", "Static Discharge"), 0.15)
            if not deck["Go for the Eyes"]:
                prefer(("Go for the Eyes",), 0.10)
        elif boss == "The Guardian" and frost < 2:
            prefer(("Glacier", "Cold Snap"), 0.16)
            prefer(("Coolheaded", "Conserve Battery"), 0.10)
        elif boss == "Slime Boss" and sum(deck[c] for c in BURST) < 2:
            prefer(BURST, 0.11)
        for card in ("Hello World", "BootSequence", "Static Discharge", "Chill"):
            if deck[card]:
                scores[card] = 0.0
        return scores


class BossValue:
    # Blend the learned outcome with the existing turn score. TurnSearch
    # subtracts twice this cost on completed, non-terminal turns.
    scale = 0.7

    def __init__(self):
        self.model = TurnValue.load(MODELS / "act1-boss.npz")

    @torch.no_grad()
    def cost(self, x):
        win, hp, left = self.model(torch.from_numpy(x)).numpy().T
        return 25 * left - 30 * hp - 4 * win


class FirstBossSearch(DefectSearch):
    def __init__(self, games):
        super().__init__(games)
        self.adaptive = True
        self.width = 5
        self.features = TurnFeatures(games.schema)
        self.forecast = BossValue()
        self.hexa = BOSSES.index("Hexaghost")
        self.guardian = BOSSES.index("The Guardian")
        self.slime = BOSSES.index("Slime Boss")

    def danger(self, state):
        s = self.s
        gap = state[:, s["incoming_max"]] - state[:, s["block"]]
        # Allow room for Burn when deciding whether to search. This is a
        # trigger only. The engine settles actual Burn, Frost and Buffer.
        boss = state[:, s["act_boss_id"]]
        burn = 4 * (boss == self.hexa)
        # Search for the Guardian's mode switch before a heavy hit and
        # account for Sharp Hide on attacks during defensive mode. The
        # learned forecast was trained on A20 starts.
        guardian = (boss == self.guardian) & (state[:, s["ascension"]] == 20)
        return guardian | ((boss != self.slime) & (gap + burn >= state[:, s["hp"]]))
