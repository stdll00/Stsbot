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


def setup(hero, search=None, rollout=None):
    global heart, policy, character, protect
    character = hero
    protect = None

    def advance(request):
        raw = rollout(request)
        return None if raw is None else raw.to_py()

    if hero == "ironclad":
        from net import Net

        policy = None
        if search and search.get("protection"):
            from policy import make_protection, setup_schema

            protect = make_protection(setup_schema(meta), advance)
        with np.load("encoder.npz") as params:
            heart = SimpleNamespace(encoder=SimpleNamespace(net=Net(meta["cfg"], params)))
    else:
        from policy import load_policy

        policy = load_policy(meta, hero, search=search, advance=advance)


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
        restriction = protect(obs) if protect else None
        if restriction:
            reasons, mask = restriction
            f["protection"] = {
                "reasons": reasons,
                "filtered": features(dict(obs, mask=mask), bank),
            }
    else:
        f = {"moves": [move(obs, a) for a in np.flatnonzero(obs["mask"])], **policy(obs)}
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
