"""Export state transitions from the native engine. The browser runs the policy itself."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from stsbot.a20 import heart
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.review import V, snapshot
from stsbot.a20.student import LAYOUT
from stsbot.a20.tactics import SOURCE, VERB

RECORDS = Path("experiments/five_hour/ironclad-previous.jsonl.gz")
# Each battle starts at the first combat decision on the given floor.
BATTLES = [
    (1, "cultist", "狂信者"),
    (5, "worm", "ジョーワーム"),
    (11, "sentries", "セントリー 3体"),
    (16, "slime", "スライムボス"),
    (33, "automaton", "ブロンズ・オートマトン"),
    (56, "heart", "堕落の心臓"),
]


def begin(record, floor):
    game = Runs(1, record["seed"], [record["game_seed"]])
    for action in record["actions"]:
        obs = snapshot(game)
        if obs["scalars"][3] == floor and obs["scalars"][9] == 1 and obs["monsters"][:, 0].any():
            return game
        if game.step([action])["terminated"][0]:
            break
    raise ValueError(f"Battle missing on floor {floor}")


def card(row):
    return V["card"][row[0]] + ("+" if row[4] else "")


def move(obs, a):
    verb, src = str(VERB[a]), int(SOURCE[a])
    name = ""
    if verb in ("PLAY", "SELECT_CARD"):
        name = card(obs["cards"][src])
    elif verb in ("USE_POTION", "DISCARD_POTION"):
        name = V["potion"][obs["potions"][src, 1]]
    return {
        "id": int(a),
        "verb": verb,
        "name": name,
        "source": src,
        "target": int(LAYOUT["tgt_row"][a]),
    }


def powers(obs, owner):
    return [[V["power"][p[1]], int(p[2])] for p in obs["powers"] if p[1] and p[0] == owner]


def describe(game, obs):
    s = obs["scalars"]
    now = {
        int(x[1]): V["move"][x[0]].split(":")[-1]
        for x in obs["intents"]
        if x[0]
        and game.schema.enums["intent_when"][x[2]] == "NOW"
        and game.schema.enums["intent"][x[4]] == "UNKNOWN"
    }
    enemies = []
    for slot, m in enumerate(obs["monsters"]):
        if not m[0] or m[10] or m[11]:
            continue
        enemies.append(
            {
                "slot": slot,
                "name": V["monster"][m[0]],
                "hp": int(m[3]),
                "max": int(m[4]),
                "block": int(m[5]),
                "intent": game.schema.enums["intent"][m[6]],
                **({"special": now[slot]} if slot in now else {}),
                "damage": int(m[7]),
                "hits": int(m[8]),
                "powers": powers(obs, slot + 1),
            }
        )
    # Keep combat piles separate from the permanent deck. An observation may
    # aggregate copies or contain several rows for the same upgraded card.
    piles = {"draw": {}, "discard": {}, "exhaust": {}}
    for r in obs["cards"]:
        if r[0]:
            pile = piles.get(game.schema.enums["loc"][r[1]].lower())
            if pile is not None:
                name = card(r)
                pile[name] = pile.get(name, 0) + int(r[3])
    return {
        "turn": int(s[9]),
        "hp": int(s[4]),
        "max": int(s[5]),
        "block": int(s[6]),
        "energy": int(s[7]),
        "draw": int(s[13]),
        "discard": int(s[14]),
        "exhaust": int(s[15]),
        "piles": piles,
        **({"overflow": True} if s[31] else {}),
        "powers": powers(obs, 0),
        "enemies": enemies,
        "incoming": int(s[game.schema.col("scalars", "incoming_max")]),
        "purpose": game.schema.enums["select_purpose"][s[20]],
        "hand": [
            {
                "slot": i,
                "name": card(r),
                "cost": int(r[6]),
                **({"attack": int(r[8])} if r[7] >= 0 and r[8] >= 0 else {}),
                **({"guard": int(r[10])} if r[9] >= 0 and r[10] >= 0 else {}),
            }
            for i, r in enumerate(obs["cards"][:10])
            if r[0]
        ],
    }


def features(obs, bank):
    net = heart.encoder.net
    tok, frac = net.encode(obs)
    x = net._embed(tok, frac)
    # These two token mixers are part of our ONNX graph. Retain the unmixed sums.
    for name in ("GLOBAL", "PLAYER"):
        i = tok.types.index(name)
        x[i] = net.weight[tok.idx[i]].sum(0, dtype=np.float32)
        if name == "PLAYER":
            knots = net.knots[name]
            phi = np.clip((np.float32(frac[name][0]) - knots[:-1]) / np.diff(knots), 0, 1)
            x[i] += phi @ net.frac[name]
    ids = np.flatnonzero(obs["mask"])
    if not np.array_equal(tok.action[-len(ids) :], ids):
        raise ValueError("Action tokens are not in legal move order")
    return {
        "refs": [bank.add(v) for v in x],
        "links": np.flatnonzero(np.stack(net._relations(tok))).tolist(),
        "moves": [move(obs, a) for a in ids],
    }


def score(obs):
    ids, context, moves = heart.encoder(obs)
    group = heart.model
    weights = (torch.from_numpy(context) @ group.left[0]) @ group.right[0]
    scores = (torch.from_numpy(moves) @ weights).tolist()
    a = group.pick(int(obs["scalars"][0]), context, moves, ids, True)
    return a, scores


def advance(game, action):
    out = game.step([action])
    events = out["events"][0]
    changes = {
        k: int(events[game.schema.col("events", k)])
        for k in ("dmg_dealt", "hp_lost", "hp_healed", "block_gained", "combat_won", "escaped")
    }
    done = out["terminated"][0]
    if done or changes["combat_won"] or changes["escaped"]:
        changes["result"] = (
            "win" if changes["combat_won"] else "escape" if changes["escaped"] else "loss"
        )
        changes["hp"] = game.result(0)["hp"] if done else int(out["scalars"][0, 4])
    return changes


def fight(record, floor, bank):
    game = begin(record, floor)
    obs = snapshot(game)
    first = features(obs, bank)
    best, scores = score(obs)
    nodes = [{**describe(game, obs), **first, "edges": {}}]
    # At combat entry the starting cards are in hand or draw. Omit any Toolbox offers.
    deck = Counter()
    for row in obs["cards"]:
        if row[0] and row[1] in (1, 2):
            deck[card(row)] += int(row[3])
    if deck.total() != obs["scalars"][game.schema.col("scalars", "deck_size")]:
        raise ValueError(f"Incomplete starting deck on floor {floor}")
    nodes[0]["deck"] = deck
    nodes[0]["relics"] = [V["relic"][r[0]] for r in obs["relics"] if r[0]]
    expected = [scores]
    # Generate a few distinct opening choices, then let the same model play each to completion.
    choices = [best]
    seen = {next(m["name"] for m in first["moves"] if m["id"] == best)}
    for i in np.argsort(-np.array(scores)):
        m = first["moves"][i]
        if m["verb"] in ("PLAY", "SELECT_CARD") and m["name"] not in seen:
            choices.append(m["id"])
            seen.add(m["name"])
            if len(choices) == 3:
                break
    for action in choices:
        game = begin(record, floor)
        current = nodes[0]
        for _ in range(CONFIG["decision_cap"]):
            changes = advance(game, action)
            current["edges"][action] = changes
            if "result" in changes:
                break
            obs = snapshot(game)
            if not obs["scalars"][9] or obs["scalars"][3] != floor:
                raise ValueError(f"Unexpected end of combat on floor {floor}")
            changes["next"] = len(nodes)
            current = {**describe(game, obs), **features(obs, bank), "edges": {}}
            nodes.append(current)
            action, scores = score(obs)
            expected.append(scores)
        else:
            raise ValueError("Combat exceeded the engine decision limit")
    return nodes, expected


def export_battles(out, model, bank_type):
    record = heart.read_records([RECORDS], model, seed=2026)[0]
    if record["index"] != 12000:
        raise ValueError("Unexpected reference run")
    directory = out / "battles"
    directory.mkdir(exist_ok=True)
    manifest = []
    checks = {}
    for floor, key, title in BATTLES:
        bank = bank_type()
        nodes, expected = fight(record, floor, bank)
        (directory / f"{key}.bin").write_bytes(b"".join(bank.bank))
        (directory / f"{key}.json").write_text(
            json.dumps(nodes, separators=(",", ":")), encoding="utf-8"
        )
        checks[key] = expected
        manifest.append({"key": key, "title": title, "floor": floor})
        print(title, len(nodes), "states", len(bank.bank), "vectors", flush=True)
    (directory / "index.json").write_text(json.dumps(manifest), encoding="utf-8")
    Path("runs/combat-expected.json").write_text(json.dumps(checks))
