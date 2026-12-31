"""Export Ironclad's grouped policy and model inputs for the advisor and combat demo."""

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, vocab_names
from torch.nn import functional as F

from scripts.combat_demo import export_battles
from scripts.heart_badges import write as write_badges
from scripts.model_versions import MODELS, check_versions
from scripts.run_demo import export_run
from scripts.seed_pages import build_engine, bundle_encoder
from stsbot.a20 import heart
from stsbot.a20.environment import Runs
from stsbot.a20.teacher import prepare
from stsbot.a20.transfer import TIE

ROOT = Path("runs/a20/teacher")
MODEL = MODELS["ironclad"]
OUT = Path("runs/advisor-site")
ORT = Path("runs/advisor/node_modules/onnxruntime-web/dist")
V = vocab_names()
FIELDS = [
    "hp",
    "max_hp",
    "gold",
    "floor",
    "deck_size",
    "energy_master",
    "act_boss_id",
    "room_kind",
    "runic_dome",
    "frozen_eye",
    "potion_slots",
]


class Network(torch.nn.Module):
    """Dynamic sequence length. Only the GLOBAL and PLAYER token mixers depend on live scalars."""

    def forward(self, tokens, relations):
        net = heart.encoder.net
        x = tokens
        parts = []
        for index, name in [(0, "GLOBAL"), (2, "PLAYER")]:
            w, b, fc1, fc2 = net.mixer[name]
            raw = x[index : index + 1]
            y = F.layer_norm(raw, (256,), torch.from_numpy(w), torch.from_numpy(b), net.eps)
            y = F.gelu(y @ torch.from_numpy(fc1.wt) + torch.from_numpy(fc1.b))
            parts.append(raw + (y @ torch.from_numpy(fc2.wt) + torch.from_numpy(fc2.b)))
        x = torch.cat((parts[0], x[1:2], parts[1], x[3:]))
        for block in heart.encoder.blocks:
            # Keep the layer norm width static for ONNX, even when the deck size changes.
            length = x.size(0)
            bias = (block.bias @ relations.flatten(1)).reshape(1, 8, length, length)
            norm = F.layer_norm(x, (256,), *block.ln1, block.eps)
            qkv = torch.addmm(block.qkv[0], norm, block.qkv[1]).reshape(length, 3, 8, 32)
            q, k, v = qkv.permute(1, 2, 0, 3).unsqueeze(1)
            values = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            merged = values[0].transpose(0, 1).reshape(length, 256)
            x = x + torch.addmm(block.proj[0], merged, block.proj[1])
            norm = F.layer_norm(x, (256,), *block.ln2, block.eps)
            hidden = F.gelu(torch.addmm(block.fc1[0], norm, block.fc1[1]))
            x = x + torch.addmm(block.fc2[0], hidden, block.fc2[1])
        x = F.layer_norm(x, (256,), *heart.encoder.norm, net.eps)
        # Reward screens use group 1, Neow and grid decisions use group 2.
        weights = torch.stack(
            [(x[0] @ heart.model.left[g]) @ heart.model.right[g] for g in (1, 2, 0)]
        )
        logits = x @ weights.T
        return logits[:, :2], logits[:, 2]


def export_model():
    torch.onnx.export(
        Network().eval(),
        (torch.zeros(19, 256), torch.zeros(3, 19, 19)),
        OUT / "ironclad-v2.onnx",
        input_names=["tokens", "relations"],
        output_names=["scores", "combat"],
        opset_version=18,
        dynamic_axes={
            "tokens": {0: "n"},
            "relations": {1: "n", 2: "n"},
            "scores": {0: "n"},
            "combat": {0: "n"},
        },
        dynamo=False,
    )


def examples():
    """Keep one real observation as a template per screen and act, including its route token."""
    records = heart.read_records([Path("experiments/ironclad/records.jsonl")])
    samples = {}
    for record in records[:15]:
        game = Runs(1, 2026, [record["game_seed"]])
        schema = game.schema
        for step, action in enumerate(record["actions"]):
            obs = game.observe()
            state = obs["scalars"][0]
            kind = schema.enums["decision_kind"][state[0]]
            act = int(state[2])
            key = None
            if kind == "NEOW" and step == 1:
                key = "neow" + str(state[37])
            elif (
                kind == "CARD_REWARD"
                and act <= 3
                and obs["cards"][0, 10, 1] == 9
                and obs["mask"][0, 240]
            ):
                key = "card" + str(act)
            elif kind == "BOSS_RELIC" and act <= 2:
                key = "boss" + str(act)
            elif kind == "DECK_SELECT" and act <= 3 and state[20] in (3, 4) and state[18] in (5, 6):
                key = ("upgrade" if state[20] == 3 else "remove") + str(act)
            if key is not None and key not in samples:
                samples[key] = {k: v[0].copy() for k, v in obs.items()}
            if len(samples) == 14:
                return samples
            game.step([action])
    return samples


def embed(obs):
    net = heart.encoder.net
    tokens, frac = net.encode(obs)
    return tokens, net._embed(tokens, frac)


def card_row(cid, meta, up):
    cost = meta[4 + up]
    dmg, block, magic = [meta[i] + up * meta[i + 1] for i in (6, 8, 10)]
    row = [cid, 8, -1, 1, up, cost, cost, dmg, -1, block, -1, magic, 0, 0, 0]
    eth, exhaust, innate = meta[12:15]
    if up and V["card"][cid - 1] in (
        "Limit Break",
        "Discovery",
        "Thinking Ahead",
        "Secret Technique",
        "Secret Weapon",
    ):
        exhaust = 0
    if up and V["card"][cid - 1] in ("Brutality", "Mind Blast", "Dramatic Entrance"):
        innate = 1
    if up and V["card"][cid - 1] == "Ghostly":
        eth = 0
    return row, [0, 0, 0, 0, 0, eth, exhaust, 0, innate, 0, 0, 0]


class Vocabulary:
    def __init__(self):
        self.bank = []
        self.refs = {}

    def add(self, vector):
        binary = vector.astype("<f4").tobytes()
        if binary not in self.refs:
            self.refs[binary] = len(self.bank)
            self.bank.append(binary)
        return self.refs[binary]

    def templates(self, samples):
        net = heart.encoder.net
        slots = {}
        fields = {}
        for name in ("GLOBAL", "PLAYER"):
            group = net.groups[name]
            slots[name] = {}
            for field in FIELDS:
                col = net.col["scalars"][field]
                if col not in group.cols:
                    continue
                i = int(np.flatnonzero(group.cols == col)[0])
                slots[name][i] = field
                fields[field] = [
                    self.add(net.weight[0 if v == 0 else group.off[i] + v])
                    for v in range(group.hi[i] + 1)
                ]
        templates = {}
        for key, obs in samples.items():
            tok, x = embed(obs)
            template = {"group": int(heart.model.groups[obs["scalars"][0]]) - 1}
            for name in ("GLOBAL", "PLAYER"):
                ids = tok.idx[tok.types.index(name)]
                template[name] = [
                    slots[name].get(i, self.add(net.weight[v])) for i, v in enumerate(ids)
                ]
            for name in ("VALUE", "ROOM"):
                template[name] = self.add(x[tok.types.index(name)])
            templates[key] = template
        return {
            "templates": templates,
            "fields": fields,
            "hpCurve": [self.add(v) for v in net.frac["PLAYER"]],
        }

    def cards(self, samples, static):
        cards = {}
        for cid, name in enumerate(V["card"][:133], 1):
            m = static["card_meta"][cid]
            if m[0] == 4:
                continue
            for up in range(1 if m[0] == 5 else 2):
                key = name + "+" * up
                row, flags = card_row(cid, m, up)
                card = cards[key] = {
                    "type": int(m[0]),
                    "reward": bool(m[2] == 1 and m[1] >= 3),
                    "deck": [],
                }
                # Identical copies in the master deck are one token with a count.
                obs = blank(samples["card1"])
                for i in range(10):
                    obs["cards"][10 + i] = row
                    obs["cards"][10 + i, 3] = i + 1
                    obs["cards_b"][10 + i] = flags
                _, x = embed(obs)
                card["deck"] = [self.add(v) for v in x[3:13]]
                for kind in ("card", "upgrade", "remove"):
                    obs = blank(samples[kind + "1"])
                    obs["cards"][10] = row
                    obs["cards_b"][10] = flags
                    obs["cards_b"][10, 0] = 1
                    obs["cards"][10, 1] = 9 if kind == "card" else 12
                    if kind == "card":
                        obs["cards"][10, 2] = 0
                    else:
                        obs["cards"][10, 14] = 8
                        for i in range(1, 10):
                            obs["cards"][10 + i] = obs["cards"][10]
                            obs["cards"][10 + i, 3] = i + 1
                            obs["cards_b"][10 + i] = obs["cards_b"][10]
                    obs["mask"][121] = 1
                    _, x = embed(obs)
                    card[kind] = [self.add(x[3]), self.add(x[-1])]
                    if kind == "upgrade":
                        card["grid"] = [self.add(v) for v in x[3:13]]
        return cards

    def option(self, base, row):
        obs = blank(base)
        obs["options"][0] = row
        obs["mask"][207] = 1
        tok, x = embed(obs)
        return [self.add(x[tok.types.index("OPTION")]), self.add(x[-1])]

    def options(self, samples, static):
        rewards = {}
        for index in range(300):
            game = Runs(1, 2026, [int(eval_seed(2026, index))])
            game.step([207])
            for row in game.observe()["options"][0, :4]:
                bonus = V["neow_type"][row[1] - 1]
                cost = V["neow_drawback"][row[2] - 1]
                key = bonus + "/" + cost
                if key not in rewards:
                    rewards[key] = {
                        "slot": int(row[3]),
                        "refs": self.option(samples["neow55"], row),
                    }
        if len(rewards) != 37:
            raise ValueError(len(rewards))
        relics = {}
        bosses = {}
        for i, name in enumerate(V["relic"][:151], 1):
            obs = blank(samples["card1"])
            obs["relics"][0, :2] = [i, -1]
            tok, x = embed(obs)
            relics[name] = self.add(x[tok.types.index("RELIC")])
            if static["relic_meta"][i, 0] == 7:
                bosses[name] = self.option(samples["boss1"], [9, i, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
        obs = blank(samples["card1"])
        obs["mask"][240] = 1
        tok, x = embed(obs)
        return {
            "neow": rewards,
            "relics": relics,
            "bosses": bosses,
            "skip": self.add(x[-1]),
            "empty": self.add(x[tok.types.index("POTION")]),
        }


def blank(base):
    obs = {k: v.copy() for k, v in base.items()}
    for field in ("mask", "cards", "cards_b", "relics", "options", "potions"):
        obs[field].fill(0)
    obs["potions"][:2, 0] = 1
    return obs


def copy_site_asset(source, target, revision):
    """Give first-party modules a shared cache key, including all nested imports."""
    if not revision or source.suffix not in (".html", ".mjs") and source.name != "versions.json":
        shutil.copyfile(source, target)
        return
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid build revision")
    text = source.read_text(encoding="utf8")
    if source.name == "versions.json":
        text = json.dumps({**json.loads(text), "revision": revision}, ensure_ascii=False)
    else:
        text = re.sub(
            r"""(\./[\w-]+\.(?:mjs|js|css))(?:\?v=\w+)?(?=["'])""",
            rf"\1?v={revision}",
            text,
        )
    target.write_text(text, encoding="utf8")


def main():
    check_versions()
    torch.set_num_threads(1)
    prepare(ROOT)
    heart._init(ROOT, MODEL, "ironclad")
    OUT.mkdir(parents=True, exist_ok=True)
    export_model()
    build_engine(OUT)
    bundle_encoder(ROOT, OUT)
    export_battles(OUT, MODEL, Vocabulary)
    export_run(OUT, MODEL, Vocabulary)
    samples = examples()
    print(sorted(samples), flush=True)
    static = Runs(1, 0).env.static_tables()
    vocab = Vocabulary()
    data = {
        **vocab.templates(samples),
        **vocab.options(samples, static),
        "cards": vocab.cards(samples, static),
        "tie": TIE,
    }
    (OUT / "vocab.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    (OUT / "vectors.bin").write_bytes(b"".join(vocab.bank))
    for file in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copyfile(ORT / file, OUT / file)
    for file in ("LICENSE", "NOTICE.md"):
        shutil.copyfile(ROOT / file, OUT / ("Apotheosis-" + file))
    for name in (
        "index.html",
        "versions.css",
        "versions.mjs",
        "power.mjs",
        "power-cases.json",
        "versions.json",
        "advisor.mjs",
        "advisor.css",
        "demo.css",
        "cast.png",
        "cards.png",
        "art.mjs",
        "demo.mjs",
        "run.mjs",
        "fork.mjs",
        "viewer.css",
        "stats.mjs",
        "live.mjs",
        "journal.mjs",
        "events.mjs",
        "seed.mjs",
        "seed-worker.js",
        "route.mjs",
        "route.css",
        "combat.mjs",
        "compare.mjs",
        "arena.svg",
        "inference.mjs",
        "icons.svg",
        "ONNX-LICENSE.txt",
        "names.json",
        "trials.json",
    ):
        copy_site_asset(Path("web") / name, OUT / name, os.getenv("GITHUB_SHA"))
    write_badges(OUT / "badges")
    (OUT / ".nojekyll").touch()
    print("Built", OUT, len(vocab.bank), "vectors")


if __name__ == "__main__":
    main()
