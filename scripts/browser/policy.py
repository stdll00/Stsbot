# Appended to the shared student encoder by seed_pages.bundle_students.
# Each call has one state, and all choices are legal (no batch padding).
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "Encoder" not in globals():
    from stsbot.a20.keys import KeyGuard
    from stsbot.a20.refinement import EncounterFeatures
    from stsbot.a20.silent_guide import SilentGuide
    from stsbot.a20.student import LAYOUT, OFFSETS, TABLES, Encoder, layout


def load_policy(meta, hero, directory=".", *, previous=False):
    global vocab_names, VERB, SOURCE, REWARDS, CARDS, RELICS

    VERB = np.asarray(layout.VERBS)[LAYOUT["verb"]]
    SOURCE = LAYOUT["src_row"]
    REWARDS = meta["v"]["reward_type"]
    CARDS = meta["v"]["card"]
    RELICS = meta["v"]["relic"]

    def vocab_names():
        return {name: values[1:] for name, values in meta["v"].items()}

    class Schema:
        enums = meta["enums"]

        def code(self, table, name):
            return self.enums[table].index(name)

        def col(self, table, name):
            return meta["columns"][table].index(name)

        def __getitem__(self, table):
            fields = meta["columns"][table]
            return SimpleNamespace(
                columns=[SimpleNamespace(name=k, offset=i) for i, k in enumerate(fields)]
            )

    schema = Schema()
    filename = hero + ("-previous.npz" if previous else ".npz")
    with np.load(Path(directory) / filename) as data:
        if str(data["character"]) != hero or any(
            k.startswith(("approach.", "shop_ranker", "finale.", "gauntlet.", "combat."))
            for k in data.files
        ):
            raise ValueError("Unexpected policy")
        encoder = Encoder(schema, hero, tactical=bool(data.get("tactical", False)))
        # Avoid decompressing the critic and the roll-out model in the browser.
        params = {
            k: data[k]
            for k in data.files
            if not k.startswith(("critic.", "forecast.")) and ".value." not in k
        }
    late = params.get("endgame_floor")
    city = "city.emb.weight" in params
    fields = encoder.scalars
    guide = None
    if "guide_options" in params:
        if hero != "silent" or late is None:
            raise ValueError("Unexpected Silent guide")
        guide = SilentGuide.load(params).selector(schema, fields)
    if (late is None) != ("refine_states" not in params):
        raise ValueError("Expected both refinement heads or neither")
    if late is not None:
        encoder_tables = (*TABLES, "relics")
        extra = EncounterFeatures(schema)
        guard = KeyGuard(schema)
        reward = schema.code("decision_kind", "CARD_REWARD")
        take, skip = map(layout.VERBS.index, ("SELECT_CARD", "SKIP"))
    else:
        encoder_tables = TABLES

    def linear(x, key):
        return x @ params[key + ".weight"].T + params.get(key + ".bias", 0)

    def norm(x, key):
        centered = x - x.mean(axis=-1, keepdims=True)
        std = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
        return centered / std * params[key + ".weight"] + params[key + ".bias"]

    def silu(x):
        return x / (1 + np.exp(np.minimum(-x, 80)))

    def boss_fight(s):
        return city and s[fields.floor] == 33 and s[fields.turn] > 0

    def scores(obs):
        batch = {k: obs[k][None] for k in encoder_tables}
        state, moves, ids, _ = encoder(batch)
        state, moves, ids = state[0], moves[0], ids[0]
        embedded = params["embedding.weight"][ids].reshape(len(ids), -1)
        inputs = np.concatenate((moves, embedded), axis=1)
        choices = linear(silu(linear(inputs, "move.0")), "move.2")
        combined = np.concatenate((state, choices.mean(axis=0)))
        context = linear(silu(linear(combined, "context.0")), "context.2")
        hidden = linear(silu(choices + context), "policy.1")
        logits = linear(silu(hidden), "policy.3").ravel()
        if late is None:
            return logits

        # Single-position equivalent of Refinement.forward. All rows are legal.
        s = obs["scalars"]
        head = "endgame." if s[fields.floor] >= late else "refine."
        if boss_fight(s):
            head = "city."
        embedding = params[head + "emb.weight"][ids].reshape(len(ids), -1)
        inputs = np.concatenate((moves, embedding, choices / 10), axis=1)
        options = silu(linear(inputs, head + "options.0"))
        options = norm(linear(options, head + "options.2"), head + "options.3")
        rich = np.concatenate((state, extra(batch)[0]))
        common = silu(norm(linear(rich, head + "common.0"), head + "common.1"))
        actor = np.concatenate((common, context / 10, options.mean(axis=0)))
        actor = silu(linear(actor, head + "actor.0"))
        actor = norm(linear(actor, head + "actor.2"), head + "actor.3")
        delta = np.concatenate((options, options * actor), axis=1)
        delta = silu(linear(delta, head + "delta.0"))
        delta = silu(linear(delta, head + "delta.2"))
        prior = np.maximum(0.70 * (logits - logits.max()), -8)
        result = prior + linear(delta, head + "delta.4").ravel()
        prefs = params.get(head + "draft.preferences")
        if prefs is not None and s[encoder.scalars.decision_kind] == reward:
            verb = ids[:, 0]
            row = prefs[np.where(verb == take, ids[:, 1] - OFFSETS[1], 0)]
            size = np.clip((state[13] - 0.75) * 4, -1, 2)
            bonus = 6 * (row[:, 0] + row[:, 1] * size)
            result = params[head + "draft.scale"] * result + bonus * (
                (verb == take) | (verb == skip)
            )
        return result

    def guided(obs):
        if guide is None:
            return None
        kinds, last, pick = guide
        s = obs["scalars"]
        if s[fields.decision_kind] in kinds and s[fields.floor] <= last:
            return pick({k: obs[k][None] for k in encoder_tables}, 0)
        return None

    def predict(obs):
        values = scores(obs)
        result = {"scores": values.tolist()}
        if late is not None:
            if boss_fight(obs["scalars"]):
                result["city"] = True
            action = guided(obs)
            if action is not None:
                result["guide"] = int(action)
            else:
                action = np.flatnonzero(obs["mask"])[values.argmax()]
            change = guard.restrict(obs, action)
            if change:
                reason, mask = change
                view = dict(obs, mask=mask)
                action = guided(view)
                if action is None:
                    action = np.flatnonzero(mask)[scores(view).argmax()]
                # Preserve the full ranking and all legal options for manual play.
                result["keyGuard"] = {
                    "reason": reason,
                    "action": int(action),
                }
        return result

    return predict
