"""Batched, public-information lookahead for a live combat decision."""

import numpy as np

if "TurnFeatures" not in globals():
    from stsbot.a20.box_plan import BoxPlan
    from stsbot.a20.combat_value import TurnFeatures
    from stsbot.a20.cycles import EscapePlanGuard
    from stsbot.a20.deck_power import DeckPower
    from stsbot.a20.stance_plan import StancePlan
    from stsbot.a20.tactics import SOURCE, VERB


def make_search(meta, schema, config, advance, batch_scores, evaluate, hero="silent"):
    strength = (
        DeckPower(meta, hero, VERB, SOURCE, require_cycle=config["deckPower"] != "broad")
        if config.get("deckPower")
        else None
    )
    box = (
        BoxPlan(meta, VERB, SOURCE, config["boxPlan"], attack_ids=config.get("boxAttacks", ()))
        if hero == "watcher" and config.get("boxPlan")
        else None
    )
    stance = (
        StancePlan(meta, VERB, SOURCE, config["stancePlan"])
        if hero == "watcher" and config.get("stancePlan")
        else None
    )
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
    city = config.get("city")
    act3 = config.get("act3") or config.get("eliteSearch")
    elite_kind = schema.code("room_symbol", "ELITE")
    # Only the three trained encounters. Event fights can also occur on Act III floors.
    elite_ids = {
        meta["v"]["monster"].index(name) for name in ("GiantHead", "Nemesis", "Reptomancer")
    }
    # The local ladder can opt in at a particular single-boss ascension.
    # Retain the original A0-only behavior for all existing configurations.
    single_level = config.get("silentAscension", 0)
    spear_ids = (
        {meta["v"]["monster"].index(name) for name in ("SpireShield", "SpireSpear")}
        if hero == "silent" and config.get("spearSearch")
        else None
    )
    heart_id = (
        meta["v"]["monster"].index("CorruptHeart")
        if hero == "silent" and config.get("a0Heart")
        else None
    )
    enemy = schema.col("monsters", "monster_id")
    encounter = config.get("encounter")
    # A manual fork inside the double boss must reuse the decision made at entry.
    pair = config.get("pair")

    def unpack(raw, n):
        out = {}
        pos = 0
        for name, dtype, shape, size in layout:
            out[name] = np.frombuffer(raw, dtype, n * size, pos).reshape((n, *shape))
            pos += out[name].nbytes
        return out

    def follow(out, live, head):
        indices = np.flatnonzero(live)
        legal = out["mask"][indices]
        moves = legal.argmax(1)
        choose = legal.sum(1) > 1
        if choose.any():
            batch = {k: v[indices[choose]] for k, v in out.items()}
            logits = batch_scores(batch, head)
            # Only legal choices have scores. Scatter into a rectangular batch.
            scores = np.full(batch["mask"].shape, -np.inf, dtype=np.float32)
            scores[batch["mask"] != 0] = logits
            moves[choose] = scores.argmax(1)
        return moves

    supplies = config.get("supplies")
    rest = schema.code("decision_kind", "CAMPFIRE")
    shop = schema.code("decision_kind", "SHOP")
    deck = schema.code("decision_kind", "DECK_SELECT")
    reward = schema.code("decision_kind", "CARD_REWARD")

    def prepare(obs, prior, kind):
        """Compare visible deck and shop choices through the upcoming elite fight."""
        actions = np.flatnonzero(obs["mask"])
        if kind == shop and not any(VERB[a] == "SKIP" for a in actions):
            return None  # Opening the store, or returning to the map.
        if kind == deck:
            actions = np.array([a for a in actions if VERB[a] == "SELECT_CARD"])
        if len(actions) < 2 or prior not in actions:
            return None
        trials = supplies["trials"]
        limit = supplies["turns"]
        # Common artificial worlds for all choices, including the original recommendation.
        seeds = 7307321 + 104729 * np.arange(trials)
        moves = np.repeat(actions, trials)
        ids = np.arange(len(moves))
        scores = np.zeros(len(moves), dtype=np.float32)
        request = np.empty((len(ids), 3), dtype=np.int32)
        request[:, 2] = np.tile(seeds, len(actions))
        for depth in range(96):
            request = request[: len(ids)]
            request[:, 0], request[:, 1] = ids, moves
            raw = advance(request)
            if raw is None:
                return None
            out = unpack(raw, len(ids))
            state = out["scalars"]
            heal, loss, dmg, clear, used = out["events"][:, events].T
            won = (clear > 0) | (state[:, s["floor"]] >= 56)
            stop = (state[:, s["floor"]] == 55) & (state[:, s["turn"]] > limit)
            done = (out["terminated"] > 0) | won | stop | (depth == 95)
            scores[ids] += 0.025 * (heal - loss) + 0.002 * dmg - 0.07 * used
            scores[ids[won]] += 4.0
            scores[ids[stop & ~won & (out["terminated"] == 0)]] += 1.5
            if done.all():
                break
            moves = follow(out, ~done, "endgame.")
            ids = ids[~done]
            request[:, 2] = -1
        samples = scores.reshape(-1, trials)
        expected = samples.mean(1) + supplies["margin"] * (actions == prior)
        if supplies.get("uncertainty"):
            # Same worlds on both sides. Discount gains driven by a few favorable shuffles.
            delta = samples - samples[actions == prior]
            expected -= supplies["uncertainty"] * delta.std(1, ddof=1) / np.sqrt(trials)
        if supplies.get("curate") and kind in (shop, reward):
            # Cards bought now dilute the opening hands of both remaining fights.
            cards = obs["cards"]
            owned = cards[cards[:, schema.col("cards", "loc")] == schema.code("loc", "DECK"), 0]
            size = int(obs["scalars"][schema.col("scalars", "deck_size")])
            for i, a in enumerate(actions):
                if VERB[a] != "SELECT_CARD":
                    continue
                card = cards[SOURCE[a]]
                cost = card[schema.col("cards", "cost")]
                penalty = (
                    0.12 * min(1, max(0, size - 15) / 10)
                    + 0.20 * (card[0] in owned)
                    + 0.15 * max(0, int(cost) - 1)
                )
                expected[i] -= penalty
        chosen = int(actions[np.argmax(expected >= expected.max() - 1e-6)])
        return {
            "action": chosen,
            "trials": trials,
            "turns": limit,
            "changed": chosen != int(prior),
            "supplies": True,
        }

    def plan(obs, prior):
        nonlocal pair, encounter
        state = obs["scalars"]
        floor = int(state[s["floor"]])
        # A0–19 reach the Shield and Spear a floor earlier than A20. Either
        # enemy may already be dead. Leave the subsequent Heart policy intact.
        if (
            spear_ids
            and state[s["ascension"]] == single_level < 20
            and state[s["decision_kind"]] == combat
            and not spear_ids.isdisjoint(obs["monsters"][:, enemy])
        ):
            return search(obs, prior, floor, state, spear=True)
        if floor == 50 and config.get("singleBoss") and state[s["ascension"]] < 20:
            return search(obs, prior, floor, state)
        city_retry = floor == 33 and city and city.get("retry") and state[s["turn"]] > 0
        if (
            config.get("assist")
            and not city_retry
            and not (config.get("eliteSearch") and 35 <= floor < 49)
        ):
            return search(obs, prior, floor, state) if floor in (50, 51, 55, 56) else None
        if (
            supplies
            and floor in (53, 54)
            and state[s["decision_kind"]] in (rest, shop, deck, reward)
        ):
            choice = prepare(obs, prior, state[s["decision_kind"]])
            if strength:
                selected = choice["action"] if choice else prior
                override = strength.choose(obs, selected)
                if override:
                    return {**(choice or {}), **override, "changed": override["action"] != prior}
            return choice
        if strength and state[s["decision_kind"]] in (shop, deck, reward):
            choice = strength.choose(obs, prior)
            if not choice and stance and floor <= 52:
                choice = stance.choose(obs, prior)
            if box:
                proposal = box.choose(obs, choice["action"] if choice else prior)
                if proposal:
                    return {**proposal, "prior": int(prior), "changed": proposal["action"] != prior}
            if choice or (stance and floor <= 52):
                return choice
        boss = city and floor == 33 and state[s["turn"]] > 0
        elite = (
            act3
            and 35 <= floor < 49
            and state[s["decision_kind"]] == combat
            and state[s["room_kind"]] == elite_kind
            and not elite_ids.isdisjoint(obs["monsters"][:, enemy])
        )
        if boss or elite:
            if not encounter or encounter["floor"] != floor:
                rule = city if boss else act3
                entry = features({k: v[None] for k, v in obs.items()}, np.array([0]))
                score = float(evaluate(entry, "boss." if boss else "act3.")[0, 0])
                active = rule.get("minimum", 0) <= score < rule["threshold"]
                encounter = {"floor": floor, "active": active}
            retry = (
                city_retry
                and not encounter["active"]
                and not state[s["runic_dome"]]
                and state[s["incoming_max"]] >= state[s["hp"]] + state[s["block"]]
            )
            result = search(obs, prior, floor, state) if encounter["active"] or retry else None
            return {"encounter": encounter, **(result or {})}
        if config.get("double") and floor in (50, 51):
            return search(obs, prior, floor, state)
        final = config.get("final")
        if final and final["first"] <= floor <= 56:
            decision = search(obs, prior, floor, state)
            if floor == 56 and strength and config.get("handFirst"):
                selected = decision["action"] if decision else prior
                action = strength.hand_first(obs, selected)
                if action is not None:
                    return {
                        **(decision or {}),
                        "handFirst": True,
                        "action": action,
                        "changed": action != prior,
                    }
            return decision
        if hero != "silent":
            return None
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

    def search(obs, prior, floor, state, *, spear=False):
        if state[s["decision_kind"]] != combat:
            return None
        # On A0–19 the Heart is on floor 55. The A20 evaluator was trained
        # with 55 = Shield and Spear, 56 = Heart. Use its encounter index
        # for scoring only, leaving the real observation and game intact.
        a0_heart = (
            heart_id is not None
            and state[s["ascension"]] == single_level < 20
            and floor == 55
            and heart_id in obs["monsters"][:, enemy]
        )
        if a0_heart:
            floor = 56
        boss, elite = floor == 33, 35 <= floor < 49
        budget = city if boss else act3 if elite else config
        single = floor == 50 and config.get("singleBoss") and state[s["ascension"]] < 20
        if single:
            budget = config["singleBoss"]
        if config.get("final") and config["final"]["first"] <= floor <= 56:
            budget = config["final"]
        if floor == 56 and config.get("heart"):
            budget = config["heart"]
        value = "boss." if boss else "act3." if elite else "late."
        if config.get("double") and floor in (50, 51):
            budget = config["double"]
            value = "double."
        if boss:
            head = "city." if hero == "silent" else "refine."
        else:
            heart_head = floor == 56 and hero == "silent" and not config.get("assist")
            head = "late.heart." if heart_head else "endgame."
        trials, turns = budget["trials"], budget["turns"]
        mask = obs["mask"]
        if hero == "silent":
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
        progress = strength.combat(obs) if strength and heart else None
        if progress:
            bonuses = np.zeros(len(ids), dtype=np.float32)

        def utility(win, hp, third):
            if boss:
                return 1.8 * win + 0.35 * hp + 0.42 * third
            if elite:
                # The third target here is the fraction of the main enemy's HP removed.
                return 1.3 * win + 1.45 * hp + 0.5 * third
            if single and config.get("assist"):
                # The third target predicts a second boss that is absent below A20.
                return 2.0 * win + 0.35 * hp
            return win + 0.8 * hp * (not heart) + 1.2 * third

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
            # These two endgame actors have no Silent value head. Reward
            # damage while conserving HP, and save potions for the Heart.
            if floor == 55 and config.get("reserve"):
                weights = config["reserve"]
                scores[ids] += (
                    (heal - loss) * weights["hp"] + dmg * 0.0035 - weights["potion"] * used
                )
            elif hero != "silent" and floor >= 55:
                scores[ids] += (heal - loss) * 0.017 + dmg * 0.0035 - 0.045 * used * (not heart)
            else:
                scores[ids] += (heal - loss) * 0.003 + dmg * 0.00032 - 0.025 * used * (not heart)
            win = clear > 0
            done = win | (out["terminated"] > 0)
            stop = (out["scalars"][:, s["turn"]] >= turn + turns) | (depth == 79)
            if hero != "silent" and floor >= 55:
                scores[ids[win]] += 4.0
                scores[ids[~done & stop]] += 1.5
            elif win.any():
                h = hp[win].clip(0, 80) / 80
                both = h if spear or floor in (50, 55) else 1
                scores[ids[win]] += utility(1, h, both)
            cut = np.flatnonzero(~done & stop)
            if len(cut) and (hero == "silent" or floor < 55):
                view = out
                if a0_heart:
                    view = dict(out, scalars=out["scalars"].copy())
                    view["scalars"][cut, s["floor"]] = floor
                p, h, both = evaluate(features(view, cut), value).T
                scores[ids[cut]] += utility(p, h, both)
            if progress:
                bonuses[ids] = np.maximum(bonuses[ids], progress(out, ~done))
                bonuses[ids[done]] = 0  # A terminal result supersedes any setup.
            live = ~done & ~stop
            if not live.any():
                break
            moves = follow(out, live, head)
            ids, hp = ids[live], hp[live]
            request[:, 2] = -1
        if progress:
            scores += bonuses
        samples = scores.reshape(-1, trials)
        expected = samples.mean(1)
        if floor == 55 and config.get("reserve"):
            risk = config["reserve"]["risk"]
            expected = (1 - risk) * expected + risk * samples.min(1)
        expected = expected + 0.018 * (actions == prior)
        # A float32 rollout can differ by a few ulps between WASM and desktop BLAS.
        chosen = int(actions[np.argmax(expected >= expected.max() - 1e-6)])
        result = {
            "action": chosen,
            "trials": trials,
            "turns": turns,
            "changed": chosen != int(prior),
        }
        if progress and bonuses.any():
            result["powerSamples"] = int((bonuses.reshape(-1, trials)[actions == chosen] > 0).sum())
        if floor == 55 and config.get("reserve"):
            result["reserve"] = True
        if a0_heart:
            result["a0Heart"] = True
        if spear:
            result["spearSearch"] = True
        if single:
            result["singleBoss"] = True
        elif floor in (50, 51):
            result["pair"] = True
        return result

    return plan
