# Appended to the shared student encoder by seed_pages.bundle_students.
# The live policy sees one observation. Search evaluates a batch of independent copies.
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "Encoder" not in globals():
    from scripts.browser.search import make_search
    from stsbot.a20.approach import Offers as make_offers
    from stsbot.a20.keys import KeyGuard
    from stsbot.a20.pattern_policy import PatternOffers, accepts
    from stsbot.a20.refinement import EncounterFeatures
    from stsbot.a20.silent_assist import SilentAssist
    from stsbot.a20.silent_engines import SilentEngines, accept
    from stsbot.a20.silent_guide import SilentGuide
    from stsbot.a20.student import LAYOUT, OFFSETS, TABLES, Encoder, layout


def setup_schema(meta):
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

    return Schema()


def load_policy(meta, hero, directory=".", *, previous=False, search=None, advance=None):
    schema = setup_schema(meta)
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
    act3 = (search or {}).get("act3")
    assisted = (search or {}).get("assist")
    patterns = None
    if "pattern_policy" in params:
        patterns = json.loads(str(params["pattern_policy"]))
        drafts = PatternOffers(schema, hero)
        engines = SilentEngines(drafts, schema)
    if assisted:
        if hero != "silent" or not patterns:
            raise ValueError("Silent assist requires the engines checkpoint")
        assist = SilentAssist(schema)
    if search:
        if advance is None:
            raise ValueError("Expected a simulator for lookahead")
        if hero == "silent":
            with np.load(
                Path(directory) / ("silent-value.npz" if assisted else "late.npz")
            ) as value:
                params.update({"late." + k: value[k] for k in value.files})
        if search.get("double"):
            revision = "-168" if search["double"].get("checkpoint") == 168 else ""
            with np.load(Path(directory) / f"{hero}-double{revision}.npz") as value:
                params.update({"double." + k: value[k] for k in value.files})
        if search.get("city"):
            with np.load(Path(directory) / f"{hero}-city.npz") as value:
                params.update({"boss." + k: value[k] for k in value.files})
        if act3 or search.get("eliteSearch"):
            with np.load(Path(directory) / "act3.npz") as value:
                rules = json.loads(str(value["rules"]))
                params.update({"act3." + k: value[k] for k in value.files if k != "rules"})
    late = params.get("endgame_floor")
    city = "city.emb.weight" in params
    fields = encoder.scalars
    guide = None
    if "guide_options" in params:
        if hero != "silent" or late is None:
            raise ValueError("Unexpected Silent guide")
        controller = SilentGuide.load(params)
        offers = None
        if act3:
            opts = controller.options
            controller.options = replace(opts, focus={**opts.focus, "approach": rules})
            offers = make_offers(schema, fields)
        guide = controller.selector(schema, fields, offers)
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

    def align_duplicates(logits, rows, starts, ids, moves):
        # BLAS kernels can round the last few rows differently. If identical
        # action features tie for first place, keep legal order on every backend.
        peaks = np.maximum.reduceat(logits, starts)[rows]
        near = np.flatnonzero((logits < peaks) & (peaks - logits < 1e-4))
        if len(near):
            winners = np.minimum.reduceat(
                np.where(logits == peaks, np.arange(len(rows)), len(rows)), starts
            )[rows[near]]
            same = (ids[near] == ids[winners]).all(1) & (moves[near] == moves[winners]).all(1)
            tied = near[same]
            logits[tied] = peaks[tied]
        return logits

    def batch_scores(batch, head):
        state, moves, ids, actions = encoder(batch)
        # Pack legal options before the dense layers. All rollout rows use the
        # same encounter-specific policy.
        rows, cols = np.nonzero(actions >= 0)
        ids, moves = ids[rows, cols], moves[rows, cols]
        sizes = np.bincount(rows)
        starts = sizes.cumsum() - sizes

        def pool(x):
            if len(sizes) == 1:
                return x.mean(axis=0, keepdims=True)
            return np.add.reduceat(x, starts, axis=0) / sizes[:, None].astype(np.float32)

        embedded = params["embedding.weight"][ids].reshape(len(ids), -1)
        inputs = np.concatenate((moves, embedded), axis=1)
        choices = linear(silu(linear(inputs, "move.0")), "move.2")
        combined = np.concatenate((state, pool(choices)), axis=1)
        context = linear(silu(linear(combined, "context.0")), "context.2")
        hidden = linear(silu(choices + context[rows]), "policy.1")
        logits = linear(silu(hidden), "policy.3").ravel()
        if late is None:
            return align_duplicates(logits, rows, starts, ids, moves)

        embedding = params[head + "emb.weight"][ids].reshape(len(ids), -1)
        inputs = np.concatenate((moves, embedding, choices / 10), axis=1)
        options = silu(linear(inputs, head + "options.0"))
        options = norm(linear(options, head + "options.2"), head + "options.3")
        rich = np.concatenate((state, extra(batch)), axis=1)
        common = silu(norm(linear(rich, head + "common.0"), head + "common.1"))
        actor = np.concatenate((common, context / 10, pool(options)), axis=1)
        actor = silu(linear(actor, head + "actor.0"))
        actor = norm(linear(actor, head + "actor.2"), head + "actor.3")
        delta = np.concatenate((options, options * actor[rows]), axis=1)
        delta = silu(linear(delta, head + "delta.0"))
        delta = silu(linear(delta, head + "delta.2"))
        best = np.maximum.reduceat(logits, starts)[rows]
        prior = np.maximum(0.70 * (logits - best), -8)
        result = prior + linear(delta, head + "delta.4").ravel()
        prefs = params.get(head + "draft.preferences")
        if prefs is not None:
            verb = ids[:, 0]
            row = prefs[np.where(verb == take, ids[:, 1] - OFFSETS[1], 0)]
            size = np.clip((state[rows, 13] - 0.75) * 4, -1, 2)
            bonus = 6 * (row[:, 0] + row[:, 1] * size)
            result = np.where(
                batch["scalars"][rows, fields.decision_kind] == reward,
                params[head + "draft.scale"] * result + bonus * ((verb == take) | (verb == skip)),
                result,
            )
        return align_duplicates(result, rows, starts, ids, moves)

    def scores(obs):
        s = obs["scalars"]
        head = "endgame." if late is not None and s[fields.floor] >= late else "refine."
        if boss_fight(s):
            head = "city."
        if search and not assisted and hero == "silent" and s[fields.floor] == 56:
            head = "late.heart."
        return batch_scores({k: obs[k][None] for k in encoder_tables}, head)

    def evaluate(x, prefix="late."):
        x = x[:, params[prefix + "columns"]]
        net = prefix + "net."
        x = silu(norm(linear(x, net + "0"), net + "1"))
        x = silu(linear(x, net + "4"))
        x = silu(linear(x, net + "7"))
        return 1 / (1 + np.exp(np.clip(-linear(x, net + "9"), -80, 80)))

    if search:
        plan = make_search(meta, schema, search, advance, batch_scores, evaluate, hero)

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
            if search and not assisted and hero == "silent" and obs["scalars"][fields.floor] == 56:
                result["heart"] = True
            action = guided(obs)
            if action is not None:
                result["guide"] = int(action)
                state = obs["scalars"]
                if (
                    act3
                    and state[fields.floor] >= 34
                    and state[fields.decision_kind] in offers.kinds
                ):
                    offered = offers.move(
                        {k: obs[k][None] for k in encoder_tables},
                        0,
                        np.flatnonzero(obs["mask"]),
                        rules,
                    )
                    if offered is not None:
                        result["deckGuide"] = True
            else:
                action = np.flatnonzero(obs["mask"])[values.argmax()]
            if patterns and 16 <= obs["scalars"][fields.floor] < 50 and len(values) > 1:
                batch = {k: obs[k][None] for k in encoder_tables}
                draft = drafts.eligible(batch)[0]
                if draft or engines.upgrades(batch)[0]:
                    prior = action
                    if draft:
                        proposal = drafts.proposal(batch, 0, prior, planning=True)
                        if proposal and accepts(patterns, proposal):
                            action = proposal["action"]
                    candidate = engines.propose(batch, 0, prior, action)
                    if candidate and accept(patterns["silent_engines"], candidate):
                        action = candidate["action"]
                    if action != prior:
                        result["guide"] = int(action)
                        result["deckGuide"] = True
            if assisted:
                move, reason = assist.choose(obs, action, "combined")
                if move != action:
                    action = move
                    result.update(guide=int(move), silentAssist=reason)
            if search:
                decision = plan(obs, action)
                if decision:
                    if obs["scalars"][fields.floor] == 33:
                        result["city"] = True
                    result["search"] = decision
                    action = decision.get("action", action)
            # An elite search must not escape the last chance to get the green key.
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
