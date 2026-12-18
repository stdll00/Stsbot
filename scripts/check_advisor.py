"""Produce comparison fixtures from the original PyTorch model, outside the published tree."""

import json
from pathlib import Path

import numpy as np
import torch

from scripts.build_pages import MODEL, ROOT, Runs, V, blank, card_row, examples, heart


def fixtures():
    static = Runs(1, 0).env.static_tables()["card_meta"]
    for key, base in examples().items():
        kind = key.rstrip("0123456789")
        obs = blank(base)
        s = obs["scalars"]
        relics = ["Burning Blood"]
        deck = {"AscendersBane": 1, "Bash": 1, "Defend_R": 4, "Strike_R": 5}
        if kind != "neow":
            relics += ["Vajra", "Anchor"]
            deck.update({"Shrug It Off+": 2, "Inflame": 1})
            s[4], s[5], s[32] = 42, 78, 133
            s[33] = sum(deck.values())
        for i, r in enumerate(relics):
            obs["relics"][i, :2] = [V["relic"].index(r) + 1, -1]

        def add(i, name, n, obs=obs):
            cid = V["card"].index(name.rstrip("+")) + 1
            obs["cards"][i], obs["cards_b"][i] = card_row(cid, static[cid], int(name.endswith("+")))
            obs["cards"][i, 3] = n

        j = 10
        if kind in ("boss", "neow"):
            choices = []
            for i, o in enumerate(base["options"][: 4 if kind == "neow" else 3]):
                if kind == "neow":
                    choices.append(V["neow_type"][o[1] - 1] + "/" + V["neow_drawback"][o[2] - 1])
                else:
                    choices.append(V["relic"][o[1] - 1])
                obs["options"][i] = o
                obs["mask"][207 + i] = 1
        else:
            choices = (
                ["Pommel Strike+", "Armaments", "Cleave"]
                if kind == "card"
                else ["Bash", "Defend_R", "Strike_R"]
            )
            for i, name in enumerate(choices):
                add(j, name, 1 if kind == "card" else deck[name])
                obs["cards_b"][j, 0] = 1
                obs["cards"][j, 1] = 9 if kind == "card" else 12
                if kind == "card":
                    obs["cards"][j, 2] = i
                else:
                    obs["cards"][j, 14] = 8
                obs["mask"][121 + i] = 1
                j += 1
        if kind in ("card", "boss"):
            obs["mask"][240] = 1
        for name, count in deck.items():
            add(j, name, count)
            j += 1
        ids, context, moves = heart.encoder(obs)
        g = heart.model.groups[s[0]]
        scores = torch.from_numpy(moves) @ (
            (torch.from_numpy(context) @ heart.model.left[g]) @ heart.model.right[g]
        )
        pick = heart.model.pick(int(s[0]), context, moves, ids, False)
        state = {
            "kind": kind,
            "choices": choices,
            "deck": deck,
            "relics": relics,
            "act": int(s[2]),
            "floor": int(s[3]),
            "hp": int(s[4]),
            "max_hp": int(s[5]),
            "energy_master": int(s[8]),
            "boss": int(s[37]),
            "gold": int(s[32]),
            "room_kind": int(s[36]),
        }
        yield {
            "key": key,
            "state": state,
            "values": scores.tolist(),
            "best": int(np.flatnonzero(ids == pick)[0]),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    heart._init(ROOT, MODEL, "ironclad")
    Path("runs/expected.json").write_text(json.dumps(list(fixtures())))
