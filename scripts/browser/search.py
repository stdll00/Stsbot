"""Batched, public-information lookahead for one live Silent decision."""

import numpy as np

if "TurnFeatures" not in globals():
    from stsbot.a20.combat_value import TurnFeatures
    from stsbot.a20.cycles import EscapePlanGuard


def make_search(meta, schema, config, advance, batch_scores, evaluate):
    features = TurnFeatures(schema)
    guard = EscapePlanGuard(schema)
    s = features.s
    combat = schema.code("decision_kind", "COMBAT_TURN")
    events = [
        schema.col("events", name)
        for name in ("hp_healed", "hp_lost", "dmg_dealt", "combat_won", "potions_used")
    ]
    tables = [
        *meta["tables"],
        ("events", "<i4", [len(meta["columns"]["events"])]),
        ("terminated", "u1", []),
    ]
    layout = [(name, np.dtype(dt), tuple(shape), int(np.prod(shape))) for name, dt, shape in tables]
    trials, turns = config["trials"], config["turns"]
    # A manual fork inside the double boss must reuse the decision made at entry.
    pair = config.get("pair")

    def unpack(raw, n):
        out = {}
        pos = 0
        for name, dtype, shape, size in layout:
            out[name] = np.frombuffer(raw, dtype, n * size, pos).reshape((n, *shape))
            pos += out[name].nbytes
        return out

    def follow(out, live, heart):
        indices = np.flatnonzero(live)
        legal = out["mask"][indices]
        moves = legal.argmax(1)
        choose = legal.sum(1) > 1
        if choose.any():
            batch = {k: v[indices[choose]] for k, v in out.items()}
            logits = batch_scores(batch, "late.heart." if heart else "endgame.")
            # Only legal choices have scores. Scatter into a rectangular batch.
            scores = np.full(batch["mask"].shape, -np.inf, dtype=np.float32)
            scores[batch["mask"] != 0] = logits
            moves[choose] = scores.argmax(1)
        return moves

    def plan(obs, prior):
        nonlocal pair
        state = obs["scalars"]
        floor = state[s["floor"]]
        if floor == 50 and pair is None:
            entry = features({k: v[None] for k, v in obs.items()}, np.array([0]))
            pair = bool(evaluate(entry)[0, 0] < config["threshold"])
        if floor in (50, 51):
            if pair is None:
                raise ValueError("Missing double boss entry")
            if not pair:
                return {"pair": False}
            return search(obs, prior, floor, state) or {"pair": True}
        if floor not in (55, 56):
            return None
        return search(obs, prior, floor, state)

    def search(obs, prior, floor, state):
        if state[s["decision_kind"]] != combat:
            return None
        mask = guard({k: v[None] for k, v in obs.items()})["mask"][0]
        actions = np.flatnonzero(mask)
        guarded = not mask[prior]
        if guarded:
            prior = actions[0]
        if len(actions) <= 1:
            return {"action": int(prior), "guard": True} if guarded else None

        # Each move gets the same artificial worlds, independent of the run seed.
        turn = int(state[s["turn"]])
        seeds = 9707533 + 7919 * turn + 104729 * np.arange(trials)
        moves = np.repeat(actions, trials)
        ids = np.arange(len(moves))
        scores = np.zeros(len(ids), dtype=np.float32)
        hp = np.full(len(ids), state[s["hp"]], dtype=np.float32)
        heart = floor == 56
        request = np.empty((len(ids), 3), dtype=np.int32)
        request[:, 2] = np.tile(seeds, len(actions))
        for depth in range(80):
            request = request[: len(ids)]
            request[:, 0], request[:, 1] = ids, moves
            raw = advance(request)
            if raw is None:
                return {"action": int(prior), "guard": True} if guarded else None
            out = unpack(raw, len(ids))
            heal, loss, dmg, clear, used = out["events"][:, events].T
            hp += heal - loss
            scores[ids] += (heal - loss) * 0.003 + dmg * 0.00032 - 0.025 * used * (not heart)
            win = clear > 0
            done = win | (out["terminated"] > 0)
            stop = (out["scalars"][:, s["turn"]] >= turn + turns) | (depth == 79)
            if win.any():
                h = hp[win].clip(0, 80) / 80
                both = h if floor in (50, 55) else 1
                scores[ids[win]] += 1 + 0.8 * h * (not heart) + 1.2 * both
            cut = np.flatnonzero(~done & stop)
            if len(cut):
                p, h, both = evaluate(features(out, cut)).T
                scores[ids[cut]] += p + 0.8 * h * (not heart) + 1.2 * both
            live = ~done & ~stop
            if not live.any():
                break
            moves = follow(out, live, heart)
            ids, hp = ids[live], hp[live]
            request[:, 2] = -1
        expected = scores.reshape(-1, trials).mean(1) + 0.018 * (actions == prior)
        chosen = int(actions[expected.argmax()])
        result = {
            "action": chosen,
            "trials": trials,
            "turns": turns,
            "changed": chosen != int(prior),
        }
        if floor in (50, 51):
            result["pair"] = True
        return result

    return plan
