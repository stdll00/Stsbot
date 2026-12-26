"""Use the pinned LainXt encoder and offline policies only when training."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import torch
from sts_env import vocab_names

from stsbot.a20.characters import PROFILES

REVISION = "c25978835646cac78e90f2fd0860b827a90444dd"
SOURCE_URL = f"https://raw.githubusercontent.com/LainXt/slay-the-spire/{REVISION}"
CACHE = Path("runs/lainxt")
HASHES = {
    "canonical_ids.py": "53b3a8fa2a4ecee21a0c6cbe2ba46982206c8b2d97b36fe0a410b2c2c5a32e87",
    "rl/schema.py": "72747a2a21ee45067f3396abb327187a172baa378b1a2ed895f97ae084c6df90",
    "rl/encoder.py": "828f6ec979dafbc8c66d5480f0231d9c91e74e3dbc717ce628bad3034850bd8c",
    "rl/model.py": "9c58b60d4a666efe00cfea61a9981413c2e6c475c6373253f1d82e5a49e9e71e",
    "local_policy.py": "460e356704523fb14256c9f720de57a0b4636443f5864697721356ad8867a522",
    "run_strategy.py": "707d65a8e258a8db6f6d9c3dc815b899a6ca1cd970b8c75d32e5ae5baf5a4333",
    "heart_policy.py": "97fd807166ad9d7adb6697da68e099db617942b962e18ea42561ed2e3c69995c",
    "expert_policy.py": "a73138534a777fa201bf458e97ced7a1e53a36d79a0814b076bccdb2c23adb7f",
    "decision.py": "df873d58d95ff3358869967e70d7bc8b00bae4e7f9875da0078a2e3796fb1f3f",
    "policies/heart-expanded.json": "6a3f8cd22a8fedd57f9af3d276bb8e195fd29326002866ec0af7ebe5b75a681c",
    "policies/rl_ooc_silent.pt": "88d4c346591d7ed86cc384116bab4d2f7fde32b87f2c99b2583308f9f4a7fb06",
    "policies/rl_ooc_defect.pt": "746ec237f4d7f035f0dc3b0a1c2d286d2ea4c5466b51bfadf12ad1101ce03d62",
    "policies/rl_ooc_watcher.pt": "8ddae1a517d7f990805b5ec40ca2954ed0ca83f4ff4462eb8669eed2c710393b",
}


def prepare():
    for name, expected in HASHES.items():
        path = CACHE / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urllib.request.urlopen(f"{SOURCE_URL}/{name}", timeout=60) as response:
                raw = response.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected teacher file: {name}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)


class Teacher:
    def __init__(self, ch, screens):
        prepare()
        sys.path.insert(0, str(CACHE.resolve()))
        from canonical_ids import (
            canonical_boss_id,
            canonical_card_base,
            canonical_relic_id,
            card_cost_band,
        )
        from rl.encoder import encode_decision
        from rl.model import OutOfCombatNet, collate_batch

        self.character = PROFILES[ch].player_class
        self.screens = screens
        self.encode = encode_decision
        self.collate = collate_batch
        self.heart = json.loads((CACHE / "policies/heart-expanded.json").read_text(encoding="utf8"))
        checkpoint = torch.load(
            CACHE / f"policies/rl_ooc_{ch}.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["meta"]["character"] != self.character:
            raise ValueError("Incorrect teacher character")
        self.net = OutOfCombatNet(**checkpoint["config"])
        self.net.load_state_dict(checkpoint["state_dict"])
        self.net.eval()
        names = vocab_names()
        self.cards = [""] + [canonical_card_base(c) for c in names["card"]]
        self.relics = [""] + [canonical_relic_id(r) for r in names["relic"]]
        self.bosses = [None] + [canonical_boss_id(b) for b in names["encounter"]]
        self.cost = {c: {"high": 2, "zero": 0}.get(card_cost_band(c), 1) for c in self.cards}

    def decision(self, obs, i, sample):
        # Mirror the grouped deck and cost bands in upstream train_offline_ooc.
        from stsbot.a20.ooc import CAMP, CARDS, RELICS

        kind, _, ids, upgrades, context = sample
        s = self.screens.s
        raw = obs["scalars"][i]
        deck = [
            {
                "id": self.cards[c],
                "copies": int(n),
                "cost": self.cost[self.cards[c]],
                "upgrades": 0,
                "type": "CURSE" if self.cards[c] == "AscendersBane" else "SKILL",
            }
            for c, n in enumerate(context[7 : 7 + CARDS])
            if n
        ]
        options = []
        if kind == 0:
            offers = []
            for cid, up in zip(ids, upgrades, strict=True):
                if cid == 0:
                    options.append({"action": "skip", "token": "skip"})
                else:
                    c = self.cards[cid]
                    options.append({"action": "choose", "index": len(offers), "token": f"card:{c}"})
                    offers.append(
                        {"id": c, "name": c, "cost": self.cost[c], "type": "SKILL", "upgrades": up}
                    )
            screen = {"cards": offers, "skip_available": 0 in ids}
        else:
            if kind == 1:
                labels = [CAMP[t - CARDS - RELICS].removesuffix("Option").lower() for t in ids]
                screen = {"rest_options": labels}
            else:
                labels = [self.relics[t - CARDS] for t in ids]
                screen = {"relics": [{"id": r, "name": r} for r in labels]}
            options = [
                {"action": "choose", "index": j, "token": "choose:" + v.casefold()}
                for j, v in enumerate(labels)
            ]
        state = {
            "class": self.character,
            "ascension_level": 20,
            "act": int(raw[s["act"]]),
            "floor": int(raw[s["floor"]]),
            "current_hp": int(raw[s["hp"]]),
            "max_hp": int(raw[s["max_hp"]]),
            "gold": int(raw[s["gold"]]),
            "act_boss": self.bosses[raw[s["act_boss_id"]]],
            "keys": {k: bool(raw[s[k + "_key"]]) for k in ("ruby", "emerald", "sapphire")},
            "relics": [{"id": self.relics[r]} for r in obs["relics"][i, :, 0] if r],
            "potions": [],
            "screen_state": screen,
            "screen_type": ("CARD_REWARD", "REST", "BOSS_REWARD")[kind],
            "decision": {
                "area": "deckbuilding" if kind == 0 else "event",
                "context": {
                    "deck": {"cards": sorted(deck, key=lambda c: c["id"])},
                    "combat_history": [],
                },
            },
        }
        return self.encode(state, options, heart_model=self.heart)

    @torch.no_grad()
    def targets(self, obs):
        samples, encoded, indices = [], [], []
        for i, idx in enumerate(obs["index"]):
            sample = self.screens.sample(obs, i)
            if sample is None:
                continue
            samples.append(sample)
            indices.append(idx)
            encoded.append(self.decision(obs, i, sample))
        targets = []
        for i in range(0, len(encoded), 256):
            batch = self.collate(encoded[i : i + 256])
            logits, _ = self.net(batch)
            if not torch.isfinite(logits).all():
                raise ValueError("Teacher produced invalid scores")
            targets.extend(
                z[: len(e["cand_ent_ids"])]
                for z, e in zip(logits, encoded[i : i + 256], strict=True)
            )
        return samples, targets, indices
