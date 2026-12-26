"""A small, permutation-equivariant policy over the current legal choices."""

import json
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
from sts_env import layout, vocab_names
from torch import nn
from torch.nn import functional as F

from .characters import DEFAULT, PROFILES
from .features import TacticalFeatures

TABLES = [
    "mask",
    "scalars",
    "cards",
    "cards_b",
    "hand_dmg",
    "potions",
    "options",
    "paths",
    "monsters",
    "powers",
    "orbs",
]
LAYOUT = layout.build_layout()
# Separate categorical vocabularies, all with a shared embedding width.
VOCABS = (9, 512, 128, 64, 16, 256, 16)
OFFSETS = np.cumsum((0, *VOCABS[:-1]))


class Choices(NamedTuple):
    state: torch.Tensor
    moves: torch.Tensor
    ids: torch.Tensor
    actions: torch.Tensor  # engine action number, or -1 for padding

    @property
    def free_kills(self):
        return self.moves[:, :, 0].bool() & (self.actions >= 0)

    def take(self, index):
        actions = self.actions[index]
        width = int((actions >= 0).sum(1).max())
        return Choices(
            self.state[index],
            self.moves[:, :width][index],
            self.ids[:, :width][index],
            actions[:, :width],
        )

    @classmethod
    def cat(cls, batches):
        width = max(b.actions.size(1) for b in batches)

        def pad(t, value=0):
            spec = (0, width - t.size(1))
            return F.pad(t, (0, 0, *spec) if t.ndim == 3 else spec, value=value)

        return cls(
            torch.cat([b.state for b in batches]),
            torch.cat([pad(b.moves) for b in batches]),
            torch.cat([pad(b.ids) for b in batches]),
            torch.cat([pad(b.actions, -1) for b in batches]),
        )

    def engine_actions(self, picks):
        return self.actions.gather(1, picks[:, None]).squeeze(1).numpy()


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
        return Choices(*map(torch.from_numpy, (globals_, moves, ids, actions)))


class Student(nn.Module):
    def __init__(self, states, moves, character=DEFAULT, tactical=False):
        self.tactical = tactical
        self.character = character
        super().__init__()
        self.forecast = None
        self.refine = None
        self.endgame = None
        self.endgame_floor = None
        self.city = None
        self.guide = None
        self.pattern_policy = None
        self.dims = (states, moves)
        self.embedding = nn.Embedding(sum(VOCABS), 8)
        self.move = nn.Sequential(
            nn.Linear(moves + 8 * len(VOCABS), 64), nn.SiLU(), nn.Linear(64, 64)
        )
        self.context = nn.Sequential(nn.Linear(states + 64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.policy = nn.Sequential(nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.critic = nn.Sequential(nn.SiLU(), nn.Linear(64, 1))

    def encoder(self, schema):
        if self.refine is not None:
            from .refinement import RichEncoder

            encode = RichEncoder(schema, self.character, self.tactical)
            if self.guide is not None:
                encode = self.guide.bind(encode, schema)
            if self.pattern_policy is not None:
                from .pattern_policy import bind

                return bind(self, encode, schema)
            return encode
        return Encoder(schema, self.character, self.tactical)

    def forward(self, x):
        embedding = self.embedding(x.ids).flatten(2)
        choices = self.move(torch.cat([x.moves, embedding], dim=2))
        legal = x.actions >= 0
        pooled = (choices * legal.unsqueeze(-1)).sum(1) / legal.sum(1, keepdim=True)
        context = self.context(torch.cat([x.state[:, : self.dims[0]], pooled], dim=1))
        logits = self.policy(choices + context[:, None, :]).squeeze(-1)
        if self.refine is not None:
            scores, value = self.refine(x, logits, choices, context, legal)
            if self.endgame is not None:
                # Encoder's second numeric feature is the public floor divided by 57.
                floors = (x.state[:, 1] * 57).round()
                if self.city is not None:
                    # Only the Act 2 fight. Leave its rewards and map decisions alone.
                    second_boss = (floors == 33) & (x.state[:, 6] > 0)
                    if second_boss.any():
                        other, estimate = self.city(x, logits, choices, context, legal)
                        scores = torch.where(second_boss[:, None], other, scores)
                        value = torch.where(second_boss, estimate, value)
                late = floors >= self.endgame_floor
                if late.any():
                    other, estimate = self.endgame(x, logits, choices, context, legal)
                    scores = torch.where(late[:, None], other, scores)
                    value = torch.where(late, estimate, value)
            return scores, value
        return logits.masked_fill(~legal, -1e9), self.critic(context).squeeze(-1)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.city is not None and (
            self.character != "silent"
            or self.refine is None
            or self.endgame is None
            or self.endgame_floor is None
            or self.endgame_floor <= 33
        ):
            raise ValueError("Act 2 combat requires a Silent actor before the late policy")
        meta = {} if self.forecast is None else {"forecast_scale": self.forecast.scale}
        if self.pattern_policy is not None:
            if self.refine is None:
                raise ValueError("A pattern policy requires a refined base")
            meta["pattern_policy"] = json.dumps(self.pattern_policy, allow_nan=False)
        if self.refine is not None:
            meta["refine_states"] = self.refine.states
        if self.endgame is not None:
            meta["endgame_floor"] = self.endgame_floor
        if self.guide is not None:
            if self.character != "silent" or self.refine is None:
                raise ValueError("The Silent guide requires a refined Silent policy")
            meta.update(self.guide.metadata())
        with path.open("wb") as f:
            np.savez_compressed(
                f,
                dims=self.dims,
                tactical=self.tactical,
                character=self.character,
                **meta,
                **{k: v.cpu().numpy() for k, v in self.state_dict().items()},
            )

    @classmethod
    def load(cls, path, character=DEFAULT):
        with np.load(path, allow_pickle=False) as data:
            PROFILES[character].check(data)
            model = cls(
                *map(int, data["dims"]),
                character=character,
                tactical=bool(data.get("tactical", False)),
            )
            if "forecast_scale" in data:
                from .forecast import Forecast

                scale = float(data["forecast_scale"])
                if not 0 <= scale <= 1:
                    raise ValueError("Invalid forecast scale")
                model.forecast = Forecast(data["forecast.net.0.weight"].shape[1], scale)
            if "refine_states" in data:
                from .refinement import Draft, Refinement

                model.refine = Refinement(int(data["refine_states"]), model.dims[1])
                if "refine.draft.preferences" in data:
                    model.refine.draft = Draft()
                if "endgame_floor" in data:
                    model.endgame_floor = int(data["endgame_floor"])
                    model.endgame = Refinement(model.refine.states, model.dims[1])
                    if "endgame.draft.preferences" in data:
                        model.endgame.draft = Draft()
            if "city.emb.weight" in data:
                if character != "silent" or model.endgame is None or model.endgame_floor <= 33:
                    raise ValueError("Unexpected Act 2 policy")
                model.city = Refinement(model.refine.states, model.dims[1])
                if "city.draft.preferences" in data:
                    model.city.draft = Draft()
            if "guide_cards" in data:
                from .silent_guide import SilentGuide

                if character != "silent" or model.refine is None:
                    raise ValueError("Unexpected Silent guide")
                model.guide = SilentGuide.load(data)
            if "pattern_policy" in data:
                if model.refine is None:
                    raise ValueError("Missing pattern policy base")
                model.pattern_policy = json.loads(str(data["pattern_policy"]))
            model.load_state_dict(
                {
                    k: torch.from_numpy(data[k])
                    for k in data.files
                    if k
                    not in (
                        "dims",
                        "character",
                        "tactical",
                        "forecast_scale",
                        "refine_states",
                        "endgame_floor",
                        "guide_cards",
                        "guide_relics",
                        "guide_options",
                        "pattern_policy",
                    )
                }
            )
        return model.eval()
