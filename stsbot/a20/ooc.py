"""An optional distilled policy for three noncombat screens in engine 1.6."""

import numpy as np
import torch
from sts_env import vocab_names
from torch import nn

from .tactics import SOURCE, VERB

VOCAB = vocab_names()
CARDS = len(VOCAB["card"]) + 1
RELICS = len(VOCAB["relic"]) + 1
CAMP = ("RestOption", "SmithOption", "RecallOption")
KINDS = ("CARD_REWARD", "CAMPFIRE", "BOSS_RELIC")


class Screens:
    def __init__(self, schema):
        self.kinds = [schema.code("decision_kind", name) for name in KINDS]
        self.deck = schema.code("loc", "DECK")
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.camp = {VOCAB["campfire_option"].index(name) + 1: i for i, name in enumerate(CAMP)}

    def sample(self, obs, i):
        s = self.s
        row = obs["scalars"][i]
        kind = self.kinds.index(row[s["decision_kind"]])
        legal = np.flatnonzero(obs["mask"][i])
        actions, ids, upgraded = [], [], []
        cards = obs["cards"][i]
        # Card 0 denotes skip. No boss skip examples exist in the teacher's data.
        for a in legal:
            verb = VERB[a]
            src = SOURCE[a]
            upgrade = 0
            if kind == 0 and verb == "SELECT_CARD":
                token = cards[src, 0]
                upgrade = int(cards[src, 4] > 0)
            elif kind == 0 and verb == "SKIP":
                token = 0
            elif kind == 2 and verb == "SKIP":
                continue
            elif kind in (1, 2) and verb == "CHOOSE_OPTION":
                content = obs["options"][i, src, 1]
                if kind == 1:
                    if content not in self.camp:
                        return None
                    token = CARDS + RELICS + self.camp[content]
                else:
                    token = CARDS + content
            else:
                # Potions, Singing Bowl, etc. stay with the original policy.
                return None
            actions.append(int(a))
            ids.append(int(token))
            upgraded.append(upgrade)
        if len(actions) < 2:
            return None
        deck = cards[cards[:, 1] == self.deck]
        counts = np.bincount(deck[:, 0], weights=deck[:, 3], minlength=CARDS)
        relics = np.bincount(obs["relics"][i, :, 0], minlength=RELICS)
        relics[0] = 0
        hp, maximum = row[s["hp"]], row[s["max_hp"]]
        stats = [
            row[s["floor"]] / 56,
            row[s["act"]] / 4,
            hp / maximum,
            maximum / 100,
            row[s["gold"]] / 500,
            row[s["ruby_key"]],
            counts.sum() / 30,
        ]
        context = np.concatenate((stats, counts, relics)).astype(np.float32)
        return kind, actions, ids, upgraded, context


def inputs(samples):
    width = max(len(x[1]) for x in samples)

    def pad(k, fill):
        return torch.tensor([x[k] + [fill] * (width - len(x[k])) for x in samples])

    return torch.from_numpy(np.stack([x[4] for x in samples])), pad(2, -1), pad(3, 0).float()


class Distilled(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(CARDS + RELICS + len(CAMP), 32)
        self.state = nn.Sequential(nn.Linear(7 + CARDS + RELICS, 48), nn.SiLU(), nn.Linear(48, 32))
        self.score = nn.Sequential(nn.Linear(32 * 3 + 1, 48), nn.SiLU(), nn.Linear(48, 1))
        self.register_buffer("margin", torch.tensor([0.45, 0.45, 0.45]))

    def forward(self, x, ids, upgraded):
        state = self.state(x)[:, None]
        moves = self.emb(ids.clamp_min(0))
        features = torch.cat(
            (moves, state.expand_as(moves), state * moves, upgraded[:, :, None]), 2
        )
        return self.score(features).squeeze(2).masked_fill(ids < 0, -1e9)

    def bind(self, encode, schema):
        screens = Screens(schema)

        @torch.no_grad()
        def select(obs):
            pairs = []
            for i in np.flatnonzero(
                np.isin(obs["scalars"][:, screens.s["decision_kind"]], screens.kinds)
            ):
                sample = screens.sample(obs, i)
                if sample is not None:
                    pairs.append((i, sample))
            if not pairs:
                return encode(obs)
            batch = inputs([x for _, x in pairs])
            probs = self(*(t.to(self.margin.device) for t in batch)).softmax(1)
            values, index = probs.topk(2, dim=1)
            gap = (values[:, 0] - values[:, 1]).cpu().numpy()
            picks = index[:, 0].cpu().tolist()
            threshold = self.margin.cpu().numpy()
            mask = obs["mask"].copy()
            for j, (i, sample) in enumerate(pairs):
                if gap[j] >= threshold[sample[0]]:
                    mask[i] = 0
                    mask[i, sample[1][picks[j]]] = 1
            return encode(dict(obs, mask=mask))

        return select
