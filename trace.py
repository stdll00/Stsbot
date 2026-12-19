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

def option(schema, row):
    kind = schema.enums["option_kind"][row[0]]
    key, arg, extra, val = map(int, row[1:5])
    if kind == "REWARD":
        kind = V["reward_type"][key]
        key = extra if kind == "RELIC" else val
    if kind in ("BOSS_RELIC", "RELIC", "SHOP_RELIC"):
        name = V["relic"][key]
    elif kind in ("POTION", "SHOP_POTION"):
        name = V["potion"][key]
    elif kind == "NEOW":
        name = V["neow_type"][key]
        return {"kind": kind, "name": name, "cost": V["neow_drawback"][arg]}
    elif kind == "MAP":
        name = schema.enums["room_symbol"][val]
        return {"kind": kind, "name": name, "arg": arg, "node": int(row[10])}
    elif kind == "EVENT":
        name = V["event"][key]
        result = {"kind": kind, "name": name, "arg": arg, "params": row[3:6].tolist()}
        entity = {1: "card", 2: "potion", 3: "relic"}.get(row[6])
        if entity and row[7]:
            result["item"] = V[entity][row[7]] + ("+" if entity == "card" and row[8] else "")
        return result
    elif kind == "MATCH_SLOT":
        name = V["card"][key] + ("+" if extra else "")
    elif kind == "CAMPFIRE":
        name = V["campfire_option"][key]
    else:
        name = ""
    return {"kind": kind, "name": name, "arg": arg}

def run_state(schema, obs):
    s = obs["scalars"]
    return {
        "room": schema.enums["room_symbol"][s[36]],
        "event": V["event"][s[38]],
        "potions": [V["potion"][p[1]] for p in obs["potions"] if p[1]],
        "keys": [key for key, have in zip(("ruby", "emerald", "sapphire"), s[49:52]) if have],
    }

"""Encode an observation in the browser worker. The shared helpers are prepended by seed_pages."""

import json
from types import SimpleNamespace

import numpy as np

if "features" not in globals():
    from scripts.combat_demo import card, describe, features, move
    from scripts.run_demo import option, run_state

with open("encoder.json", encoding="utf8") as config:
    meta = json.load(config)
V, VERB, SOURCE = meta["v"], meta["verb"], meta["source"]
LAYOUT = {"tgt_row": meta["target"]}
schema = SimpleNamespace(
    enums=meta["enums"], col=lambda table, key: meta["columns"][table].index(key)
)
game = SimpleNamespace(schema=schema)


def setup(hero):
    global heart, policy, character
    character = hero
    if hero == "ironclad":
        from net import Net

        policy = None
        with np.load("encoder.npz") as params:
            heart = SimpleNamespace(encoder=SimpleNamespace(net=Net(meta["cfg"], params)))
    else:
        from policy import load_policy

        policy = load_policy(meta, hero)


class Bank:
    def __init__(self):
        self.rows = {}
        self.extra = bytearray()

    def add(self, v):
        key = v.astype("<f4").tobytes()
        if key not in self.rows:
            self.rows[key] = len(self.rows)
            self.extra.extend(key)
        return self.rows[key]


bank = Bank()


def encode(raw):
    obs = {}
    pos = 0
    for key, dtype, shape in meta["tables"]:
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype=dtype, count=n, offset=pos).reshape(shape)
        obs[key] = arr
        pos += arr.nbytes
    bank.extra.clear()
    if policy is None:
        f = features(obs, bank)
    else:
        f = {"moves": [move(obs, a) for a in np.flatnonzero(obs["mask"])], "scores": policy(obs)}
    f.update(run_state(schema, obs))
    s = obs["scalars"]
    kind = schema.enums["decision_kind"][s[0]]
    combat = bool(s[9] and obs["monsters"][:, 0].any())
    f.update(
        act=int(s[2]),
        floor=int(s[3]),
        gold=int(s[32]),
        hp=int(s[4]),
        max=int(s[5]),
        kind=kind,
        group=0 if combat else meta["groups"][s[0]],
    )
    if combat:
        f.update(describe(game, obs))
        if character == "defect":
            f["orbs"] = [V["orb"][r[0]] for r in obs["orbs"] if r[0]]
        if character == "watcher":
            f["stance"] = schema.enums["stance"][s[schema.col("scalars", "stance")]]
    else:
        f.update(
            purpose=schema.enums["select_purpose"][s[20]],
            deck={card(x): int(x[3]) for x in obs["cards"] if x[1] == 8},
            relics=[V["relic"][x[0]] for x in obs["relics"] if x[0]],
            cards=[card(x) for x in obs["cards"] if x[1] == 9],
        )
        for m in f["moves"]:
            if m["verb"] == "CHOOSE_OPTION":
                m.update(option(schema, obs["options"][m["source"]]))
        if kind == "MAP" and obs["options"][0, 0] == 1:
            f["map"] = obs["map"][:, :2].tolist()
    return json.dumps(f)
