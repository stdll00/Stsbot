"""Silent Heart runs with automatic routine play and explicit, resumable review points."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sts_env import eval_seed

from scripts.silent_copilot_policy import DECK_ID, HEART_ID, SHIELD_ID, TACTICS_ID, Policy
from stsbot.a20 import copilot_strategy, silent_deck
from stsbot.a20.copilot_forecast import resources
from stsbot.a20.copilot_gate import Gate
from stsbot.a20.copilot_view import action_name, describe
from stsbot.a20.environment import Runs
from stsbot.a20.keys import KeyGuard
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_heart import HEART, SCREEN, keep_actor
from stsbot.a20.silent_rewards import decision as reward_decision
from stsbot.a20.silent_shield import SHIELD, SPEAR
from stsbot.a20.tactics import VERB
from stsbot.cli import seed_value

THREATS = {"heavy_attack", "lethal_threat"}
SHIELD_ENEMIES = {SHIELD, SPEAR}


def counts(log):
    total = len(log["actions"])
    forced = len(log["forced"])
    reviews = log["reviews"]
    model = total - forced - len(reviews)
    return {
        "steps": total,
        "forced": forced,
        "automatic": model,
        "reviewed": len(reviews),
        **({"finish_checks": len(log["finishes"])} if "finishes" in log else {}),
        **({"block_checks": len(log["blocks"])} if "blocks" in log else {}),
        **({"deck_changes": len(log["deck_edits"])} if log.get("deck") else {}),
        **({"heart_checks": len(log["heart_plans"])} if log.get("heart") else {}),
        **({"shield_checks": len(log["shield_plans"])} if log.get("shield") else {}),
        "overrides": sum(r["choice"] != r["proposal"] for r in reviews),
        "automatic_pct": round(100 * model / (total - forced), 2) if total > forced else None,
    }


def current(game):
    return {k: a[0] for k, a in game.observe().items()}


def initial(
    level,
    seed,
    index,
    automatic=False,
    *,
    focus=False,
    review_rewards=False,
    deck=False,
    heart=False,
    shield=False,
):
    if shield and level != 20:
        raise ValueError("Shield mode requires an A20 run")
    if heart and level != 20:
        raise ValueError("Heart mode requires an A20 run")
    if deck and level != 20:
        raise ValueError("Deck mode requires an A20 run")
    if automatic and focus:
        raise ValueError("Focus requires interactive review")
    if review_rewards and (automatic or level != 20):
        raise ValueError("Reward review requires an interactive A20 run")
    return {
        "version": 1,
        "character": "silent",
        "ascension": level,
        "seed": seed,
        "index": index,
        "game_seed": str(int(eval_seed(seed, index))),
        "automatic_only": automatic,
        **({"review_rewards": True} if review_rewards else {}),
        **({"deck": True, "deck_edits": []} if deck else {}),
        **({"heart": True, "heart_plans": []} if heart else {}),
        **({"shield": True, "shield_plans": []} if shield else {}),
        **({"finishes": []} if focus else {}),
        "actions": [],
        "forced": [],
        "reviews": [],
        "pending": None,
    }


def token(log):
    # Includes the run and its prefix so a reply cannot slide to a different prompt.
    data = [log[k] for k in ("ascension", "game_seed", "model_id", "actions", "pending")]
    if "finishes" in log:
        data.append(log["finishes"])
    if log.get("strategy"):
        data.append("strategy")
    if log.get("tactics"):
        data.extend(("tactics", log.get("blocks", [])))
    if log.get("deck"):
        data.extend(("deck", log["deck_edits"]))
    if log.get("heart"):
        data.extend(("heart", log["heart_plans"]))
    if log.get("shield"):
        data.extend(("shield", log["shield_plans"]))
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return f"{len(log['actions'])}-{digest[:10]}"


def apply(game, action):
    return bool(_step(game, action, current(game))["terminated"][0])


def _step(game, action, obs):
    legal = np.flatnonzero(obs["mask"])
    if type(action) is not int or action not in legal:
        raise ValueError(f"Illegal action {action}")
    return game.step([action])


def _replay_block(game, obs, action, item, s):
    """Check the actual turn including resource changes, independent of the model."""
    state = obs["scalars"]
    end = VERB[action] == "END_TURN"
    if (
        state[s["floor"]] != item["floor"]
        or state[s["turn"]] != item["turn"]
        or (end and state[s["block"]] < state[s["incoming_max"]])
    ):
        raise ValueError(f"Uncovered attack in block at {item['step']}")
    before = resources(game.observe())
    out = _step(game, action, obs)
    after = out["scalars"][0]
    if (
        out["terminated"][0]
        or after[s["floor"]] != item["floor"]
        or after[s["turn"]] != item["turn"] + int(end)
        or any(
            out["events"][0, game.schema.col("events", name)]
            for name in ("hp_lost", "death", "potions_used")
        )
        or any(a < b for a, b in zip(resources(out), before, strict=True))
    ):
        raise ValueError(f"Unsafe block at {item['step']}")
    return out


def _check_checkpoint(guard, obs, item, step, choice=None):
    """Validate both the proposed ID and its visible meaning on the replayed screen."""
    legal = np.flatnonzero(obs["mask"])
    if not isinstance(item, dict) or len(legal) < 2:
        raise ValueError(f"Missing checkpoint or forced action at {step}")
    pos = {"step": step, **{k: obs["scalars"][guard.s[k]] for k in ("floor", "turn")}}
    if any(type(item.get(k)) is not int or item[k] != v for k, v in pos.items()):
        raise ValueError(f"Checkpoint position mismatch at {step}")
    pairs = [("proposal", "suggested")]
    if choice is not None:
        why = item.get("why")
        if item.get("choice") != choice or not isinstance(why, str) or not why.strip():
            raise ValueError(f"Review mismatch at {step}")
        pairs.append(("choice", "action"))
    for key, label in pairs:
        move = item.get(key)
        if (
            type(move) is not int
            or move not in legal
            or guard.restrict(obs, move)
            or item.get(label) != action_name(obs, guard.schema, move)
        ):
            raise ValueError(f"Invalid {key} or label at {step}")


def eligible_turn(gate, obs):
    state, s = obs["scalars"], gate.s
    act = state[s["act"]]
    room = gate.enums["room_symbol"][state[s["room_kind"]]]
    return (
        act < 4
        and not (act == 3 and room == "BOSS")
        and not state[s["runic_dome"]]
        and not state[s["obs_overflow"]]
        and gate.enums["decision_kind"][state[s["decision_kind"]]] == "COMBAT_TURN"
    )


def _safe_line(preview, proposal, hp):
    if not isinstance(preview, dict):
        return False
    line = preview.get("line")
    return (
        preview.get("samples") == 3
        and preview.get("deaths") == 0
        and preview.get("agreement") is True
        and preview.get("resource_used") is False
        and preview.get("hp_lost") is False
        and type(preview.get("min_hp")) is int
        and preview.get("max_hp") == preview["min_hp"] >= hp
        and isinstance(line, list)
        and 1 <= len(line) <= 28
        and line[0] == proposal
        and all(type(a) is int and 0 <= a < len(VERB) for a in line)
    )


def clean_finish(preview, proposal, hp):
    """Require a matching, lossless win with no hidden rolls or consumables."""
    return (
        _safe_line(preview, proposal, hp)
        and preview.get("wins") == 3
        and preview.get("stable") is True
    )


def clean_block(preview, proposal, hp):
    """Only visible, deterministic plays followed by a fully blocked END_TURN."""
    return (
        _safe_line(preview, proposal, hp)
        and preview.get("wins") == 0
        and preview.get("blocked") is True
        and VERB[preview["line"][-1]] == "END_TURN"
        and all(VERB[a] == "PLAY" for a in preview["line"][:-1])
    )


def _by_step(items, n):
    positions = {}
    last = -1
    if not isinstance(items, list):
        raise TypeError("Expected a list of checkpoints")
    for item in items:
        index = item.get("step") if isinstance(item, dict) else None
        if type(index) is not int or not last < index < n:
            raise ValueError("Invalid checkpoint positions")
        positions[index] = item
        last = index
    return positions


def valid_control(value):
    return type(value) is int and 0 <= value <= 6


def _check_modes(log, model_id):
    if not isinstance(model_id, str):
        raise TypeError("Invalid checkpoint model")
    for name, suffix in (
        ("shield", SHIELD_ID),
        ("heart", HEART_ID),
        ("deck", DECK_ID),
        ("tactics", TACTICS_ID),
    ):
        if model_id.endswith(suffix) != log.get(name, False):
            raise ValueError(f"Checkpoint {name} mode changed")
        model_id = model_id.removesuffix(suffix)


def _check_deck_edit(deck, guard, obs, step, edit, item, action=None):
    """Verify a recorded edit from the public state and the pre-edit proposal."""
    if item is not None and (
        item.get("deck_edit") != edit or ("deck_edit" in item) != (edit is not None)
    ):
        raise ValueError(f"Deck edit checkpoint mismatch at {step}")
    if edit is None:
        return
    prior = edit.get("prior")
    proposal = edit.get("proposal")
    legal = np.flatnonzero(obs["mask"])
    if (
        deck is None
        or type(prior) is not int
        or prior not in legal
        or guard.restrict(obs, prior)
        or type(proposal) is not int
        or proposal not in legal
        or guard.restrict(obs, proposal)
        or prior == proposal
        or proposal != (item["proposal"] if item is not None else action)
        or {k: v for k, v in edit.items() if k != "step"} != deck.review(obs, prior)
    ):
        raise ValueError(f"Invalid deck edit at {step}")


def _check_combat_plan(guard, obs, step, plan, item, action=None, *, mode):
    """Validate the recorded comparison without sampling any new draws on replay."""
    key, label = f"{mode}_plan", mode.title()
    if item is not None and (item.get(key) != plan or (key in item) != (plan is not None)):
        raise ValueError(f"{label} plan checkpoint mismatch at {step}")
    if plan is None:
        return
    options = plan.get("options")
    legal = np.flatnonzero(obs["mask"])
    monsters = obs["monsters"][:, guard.schema.col("monsters", "monster_id")]
    enemies = SHIELD_ENEMIES if mode == "shield" else {HEART}
    if (
        enemies.isdisjoint(monsters)
        or not obs["scalars"][guard.s["final_act"]]
        or not isinstance(plan.get("reason"), str)
        or not plan["reason"].strip()
        or obs["scalars"][guard.s["obs_overflow"]]
        or any(
            type(plan.get(k)) is not int or plan[k] <= 0 for k in ("samples", "horizon", "nodes")
        )
        or type(plan.get("turn")) is not int
        or plan["turn"] != obs["scalars"][guard.s["turn"]]
        or type(plan.get("prior")) is not int
        or plan["prior"] not in legal
        or type(plan.get("pick")) is not int
        or plan["pick"] != (item["proposal"] if item is not None else action)
        or not isinstance(options, list)
        or len(options) < 2
    ):
        raise ValueError(f"Invalid {label} plan at {step}")
    seen = set()
    for option in options:
        if (
            not isinstance(option, dict)
            or any(
                type(option.get(k)) is not int for k in ("action", "wins", "survived", "covered")
            )
            or option["action"] not in legal
            or option["action"] in seen
            or not 0 <= option["wins"] <= option["survived"] <= option["covered"] <= plan["samples"]
            or type(option.get("regret")) not in (int, float)
            or not 0 <= option["regret"] < math.inf
        ):
            raise ValueError(f"Invalid {label} option at {step}")
        seen.add(option["action"])
    if plan["pick"] not in seen:
        raise ValueError(f"Invalid {label} pick at {step}")
    if mode == "shield":
        reason = "break_surround" if SHIELD_ENEMIES.issubset(monsters) else "preserve_hp"
        if (
            plan["reason"] != reason
            or (plan["horizon"], plan["samples"]) != (3, 3)
            or not any(o["action"] == plan["pick"] and o["covered"] for o in options)
        ):
            raise ValueError(f"Invalid Shield plan at {step}")
        return
    wins = plan.get("actor_wins")
    if "actor_wins" not in plan or (
        wins is not None and (type(wins) is not int or not 0 <= wins <= SCREEN)
    ):
        raise ValueError(f"Invalid Heart forecast at {step}")
    keep = keep_actor(wins)
    if (
        type(plan.get("search_pick")) is not int
        or plan["search_pick"] not in seen
        or (plan["reason"] == "keep_actor") != keep
        or plan["pick"] != (plan["prior"] if keep else plan["search_pick"])
    ):
        raise ValueError(f"Invalid Heart pick at {step}")


def _check_strategy(guard, obs, item, previous, step, pending=False, *, tactics=False):
    window = copilot_strategy.boss_window(obs, guard.schema, previous)
    if item is not None:
        if "control" in item and (pending or not window or not valid_control(item["control"])):
            raise ValueError(f"Invalid boss control at {step}")
        if "pivot" in item or item["reason"] == "deck_pivot":
            plan = item.get("pivot")
            old = plan.get("wave7") if isinstance(plan, dict) else None
            prior = item["deck_edit"]["prior"] if "deck_edit" in item else item["proposal"]
            if (
                type(old) is not int
                or old not in np.flatnonzero(obs["mask"])
                or plan != copilot_strategy.pivot(obs, guard.schema, old)
                or prior != (copilot_strategy.tactical_pick(plan) if tactics else old)
                or item["reason"] != "deck_pivot"
            ):
                raise ValueError(f"Invalid deck pivot at {step}")
    if not window:
        if item is not None and (
            "boss_until" in item or item["reason"] in ("boss_opening", "boss_control")
        ):
            raise ValueError(f"Boss control outside battle at {step}")
        return
    first, until = window
    if item is None:
        if until and obs["mask"].sum() - len(blocked_by_key(obs, guard.schema)) > 1:
            raise ValueError(f"Missing boss review at {step}")
        return
    reason = "boss_opening" if first else "boss_control" if until else "follow_up"
    if (
        type(item.get("boss_until")) is not int
        or item["boss_until"] != until
        or item["reason"] != reason
    ):
        raise ValueError(f"Invalid boss window at {step}")


def restore(log):
    """Replay committed choices without asking the model to reconsider old turns."""
    if (
        log["version"] != 1
        or log["character"] != "silent"
        or log["game_seed"] != str(int(eval_seed(log["seed"], log["index"])))
    ):
        raise ValueError("Run identity mismatch")
    if "review_rewards" in log and (
        log["review_rewards"] is not True or log["ascension"] != 20 or log["automatic_only"]
    ):
        raise ValueError("Invalid reward review mode")
    game = Runs(1, 2026, [int(log["game_seed"])], "silent", ascension=log["ascension"])
    if (
        log.get("schema_hash", game.schema.schema_hash) != game.schema.schema_hash
        or log.get("static_digest", game.schema.static_digest) != game.schema.static_digest
    ):
        raise ValueError("Engine schema or static data changed")
    n = len(log["actions"])
    forced = []
    if type(log["automatic_only"]) is not bool or (
        log["automatic_only"] and (log["reviews"] or log["pending"] is not None)
    ):
        raise ValueError("Automatic baselines cannot have reviews or pending choices")
    guard = KeyGuard(game.schema)
    reviewed = _by_step(log["reviews"], n)
    finishes = _by_step(log.get("finishes", []), n)
    if ("finishes" in log and log["automatic_only"]) or reviewed.keys() & finishes.keys():
        raise ValueError("Invalid finish checks")
    if "tactics" in log and log["tactics"] is not True:
        raise ValueError("Invalid tactics mode")
    if "deck" in log and (log["deck"] is not True or log["ascension"] != 20):
        raise ValueError("Invalid deck mode")
    if ("deck_edits" in log) != log.get("deck", False):
        raise ValueError("Invalid deck edit log")
    deck = silent_deck.SilentDeck(game.schema) if log.get("deck") else None
    for mode in ("heart", "shield"):
        if mode in log and (log[mode] is not True or log["ascension"] != 20):
            raise ValueError(f"Invalid {mode.title()} mode")
        if (f"{mode}_plans" in log) != log.get(mode, False):
            raise ValueError(f"Invalid {mode.title()} plan log")
    through_pending = n + int(log["pending"] is not None)
    edits = _by_step(log.get("deck_edits", []), through_pending)
    plans = {
        mode: _by_step(log.get(f"{mode}_plans", []), through_pending)
        for mode in ("heart", "shield")
    }
    if "model_id" in log:
        _check_modes(log, log["model_id"])
    forecast = None
    for plan in plans["heart"].values():
        if forecast is not None and (keep_actor(forecast) or forecast != plan.get("actor_wins")):
            raise ValueError("Inconsistent Heart forecast")
        forecast = plan.get("actor_wins")
        if forecast is not None and type(forecast) is not int:
            raise ValueError("Invalid Heart forecast")
    blocks = _by_step(log.get("blocks", []), n)
    if "blocks" in log and (
        not log.get("tactics")
        or "finishes" not in log
        or blocks.keys() & (reviewed.keys() | finishes.keys())
    ):
        raise ValueError("Invalid block checks")
    strategy = log.get("strategy", False)
    if "strategy" in log and (strategy is not True or log["automatic_only"]):
        raise ValueError("Invalid strategy mode")
    if not strategy and any(
        key in item
        for item in [*reviewed.values(), log.get("pending") or {}]
        for key in ("control", "boss_until", "pivot")
    ):
        raise ValueError("Strategy data outside strategy mode")
    previous = None
    gate = Gate(game.schema)
    expected = None
    done = False
    for i, a in enumerate(log["actions"]):
        obs = current(game)
        if obs["mask"].sum() == 1:
            forced.append(i)
        if i in reviewed:
            _check_checkpoint(guard, obs, reviewed[i], i, a)
            expected = None
        if i in edits or i in reviewed:
            _check_deck_edit(deck, guard, obs, i, edits.get(i), reviewed.get(i), a)
        for mode, by_step in plans.items():
            if i in by_step or i in reviewed:
                _check_combat_plan(guard, obs, i, by_step.get(i), reviewed.get(i), a, mode=mode)
        if strategy:
            _check_strategy(
                guard, obs, reviewed.get(i), previous, i, tactics=log.get("tactics", False)
            )
            previous = reviewed.get(i, previous)
        if expected is not None:
            step = i - expected["step"]
            line = expected["forecast"]["line"]
            if step == len(line):
                expected = None
            elif a != line[step]:
                if obs["mask"].sum() != 1:
                    raise ValueError(f"Unreviewed change to forecast at {i}")
                expected = None
        if i in finishes or i in blocks:
            item = blocks[i] if i in blocks else finishes[i]
            check = clean_block if i in blocks else clean_finish
            _check_checkpoint(guard, obs, item, i)
            if (
                expected is not None
                or item["proposal"] != a
                or item.get("reason") not in THREATS
                or not eligible_turn(gate, obs)
                or (i in blocks and obs["scalars"][gate.s["act"]] > 2)
                or not check(item.get("forecast"), a, obs["scalars"][gate.s["hp"]])
            ):
                kind = "block" if i in blocks else "finish"
                raise ValueError(f"Invalid {kind} at {i}")
            expected = item
        if expected is not None and expected["step"] in blocks:
            out = _replay_block(game, obs, a, expected, gate.s)
        else:
            out = _step(game, a, obs)
        done = bool(out["terminated"][0])
        if done and i != n - 1:
            raise ValueError("Extra moves after terminal action")
    if forced != log["forced"] or done != ("outcome" in log):
        raise ValueError("Forced moves or outcome mismatch")
    if done:
        if log["pending"] is not None or any(log.get(k) != v for k, v in game.result(0).items()):
            raise ValueError("Terminal result mismatch")
    elif n or log["pending"] is not None:
        _check_checkpoint(guard, current(game), log["pending"], n)
        _check_deck_edit(deck, guard, current(game), n, edits.get(n), log["pending"])
        for mode, by_step in plans.items():
            _check_combat_plan(guard, current(game), n, by_step.get(n), log["pending"], mode=mode)
        if strategy:
            _check_strategy(
                guard,
                current(game),
                log["pending"],
                previous,
                n,
                pending=True,
                tactics=log.get("tactics", False),
            )
    return game


def blocked_by_key(obs, schema):
    """Report engine-legal moves the reviewer cannot take on a Heart run."""
    guard = KeyGuard(schema)
    return {
        int(move): change[0]
        for move in np.flatnonzero(obs["mask"])
        if (change := guard.restrict(obs, move)) is not None
    }


def brief(game, log):
    result = {"ascension": log["ascension"], **counts(log)}
    if "outcome" in log:
        return dict(result, **game.result(0))
    obs = current(game)
    return {
        **result,
        "at": token(log),
        **log["pending"],
        **describe(obs, game.schema),
        "blocked": blocked_by_key(obs, game.schema),
    }


class InvalidReply(ValueError):
    """Rejected before applying a move. It is safe to retry this same checkpoint."""


def decide(game, log, at, pick, why, control=None):
    pending = log.get("pending")
    if not pending or at != token(log):
        raise InvalidReply("Stale or unexpected reply. Read the current checkpoint.")
    if not isinstance(why, str) or not why.strip():
        raise InvalidReply("Supply a short reason for the choice")
    obs = current(game)
    if pick == "ok":
        pick = pending["proposal"]
    if type(pick) is not int or pick not in np.flatnonzero(obs["mask"]):
        raise InvalidReply(f"Not a legal action at {at}")
    if KeyGuard(game.schema).restrict(obs, pick):
        raise InvalidReply("Action would forfeit a required Heart key")
    record = dict(pending, choice=pick, why=why.strip(), action=action_name(obs, game.schema, pick))
    if control is not None:
        if not (log.get("strategy") and "boss_until" in pending and valid_control(control)):
            raise InvalidReply("control requires a strategy boss prompt and 0 to 6 turns")
        record["control"] = control
    log["reviews"].append(record)
    log["pending"] = None
    return pick


def advance(game, log, policy, reply=None, *, follow=False):
    """Advance until a review or terminal. 'follow' requests one more choice this turn."""
    if type(follow) is not bool:
        raise InvalidReply("follow must be a boolean")
    if "outcome" in log:
        if reply is not None:
            raise InvalidReply("This run is already complete")
        return
    if log.get("model_id", policy.model_id) != policy.model_id:
        raise ValueError("Checkpoint model changed")
    _check_modes(log, policy.model_id)
    if reply is None and log["pending"]:
        return
    if log.get("heart_plans"):
        policy.heart.screen = log["heart_plans"][-1]["actor_wins"]
    gate = Gate(game.schema, strategy=log.get("strategy", False))
    manual = decide(game, log, *reply) if reply is not None else None
    reward_view = RewardView(game.schema) if log.get("review_rewards") else None
    log.update(
        model_id=policy.model_id,
        schema_hash=game.schema.schema_hash,
        static_digest=game.schema.static_digest,
    )
    previous = log["reviews"][-1] if manual is not None and follow else None
    # This expectation only lives between prompts. Never execute a sampled move.
    expected = None
    while True:
        obs = current(game)
        st = obs["scalars"]
        floor, turn = (int(st[gate.s[k]]) for k in ("floor", "turn"))
        legal = np.flatnonzero(obs["mask"])
        if expected is not None and (floor, turn) != expected[:2]:
            expected = None
        if manual is not None:
            action, manual = manual, None
        elif len(legal) == 1:
            log["forced"].append(len(log["actions"]))
            action = int(legal[0])
        else:
            action, scores = policy.suggest()
            edit = None
            if log.get("deck") and policy.last_deck_edit is not None:
                edit = {"step": len(log["actions"]), **policy.last_deck_edit}
                log["deck_edits"].append(edit)
            combat_plans = {}
            for mode in ("shield", "heart"):
                if log.get(mode):
                    plan = getattr(policy, f"last_{mode}_plan")
                    if plan is not None:
                        record = {"step": len(log["actions"]), **plan}
                        log[f"{mode}_plans"].append(record)
                        combat_plans[f"{mode}_plan"] = record
            if not log["automatic_only"]:
                reason = gate.reason(obs, action, scores, log["reviews"])
                extra = {}
                if log.get("strategy"):
                    last = log["reviews"][-1] if log["reviews"] else None
                    prior = policy.reward_prior if log.get("tactics") or log.get("deck") else None
                    reason, extra = copilot_strategy.review(
                        obs, game.schema, last, action if prior is None else prior, reason
                    )
                # An explicit reward review still applies after strategy filters close offers.
                if (
                    not reason
                    and reward_view
                    and st[gate.s["decision_kind"]] == reward_view.reward
                    and reward_decision(game.observe(), 0, reward_view, action, mode="rewards")
                ):
                    reason = "card_reward"
                requested = previous and (floor, turn) == (previous["floor"], previous["turn"])
                if requested:
                    reason = reason or "follow_up"
                if expected is not None:
                    line = expected[2]
                    if not line or action != line[0]:
                        reason = reason or "forecast_changed"
                    elif reason in THREATS:
                        reason = None
                if reason and len(legal) - len(blocked_by_key(obs, game.schema)) > 1:
                    if edit is not None:
                        extra["deck_edit"] = edit
                    extra.update(combat_plans)
                    if log.get("tactics") and policy.last_plan:
                        extra["fight_plan"] = policy.last_plan
                    top = sorted(scores, key=scores.get, reverse=True)[:3]
                    checkpoint = {
                        "step": len(log["actions"]),
                        "floor": floor,
                        "turn": turn,
                        "reason": reason,
                        "proposal": action,
                        "suggested": action_name(obs, game.schema, action),
                        "ml_top": [[k, round(scores[k], 5)] for k in top],
                        **extra,
                    }
                    if (
                        "finishes" in log
                        and not requested
                        and expected is None
                        and reason in THREATS
                        and eligible_turn(gate, obs)
                    ):
                        preview = policy.preview(action)
                        checkpoint["forecast"] = preview
                        hp = int(st[gate.s["hp"]])
                        blocked = (
                            log.get("tactics")
                            and st[gate.s["act"]] <= 2
                            and clean_block(preview, action, hp)
                        )
                        if blocked or clean_finish(preview, action, hp):
                            log.setdefault("blocks" if blocked else "finishes", []).append(
                                checkpoint
                            )
                            expected = (floor, turn, preview["line"].copy())
                            reason = None
                    if reason:
                        log["pending"] = checkpoint
                        return
        if expected is not None:
            line = expected[2]
            # Forced steps count too. A mismatch invalidates the rest of the line.
            if not line or line.pop(0) != action:
                line.clear()
        done = apply(game, action)
        log["actions"].append(action)
        if done:
            log.update(game.result(0))
            return


def save(path, log, original):
    """Reject concurrent writers and only publish a complete JSON snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    lock = path.with_suffix(path.suffix + ".lock")
    try:
        raw = (json.dumps(log, ensure_ascii=False, indent=2) + "\n").encode()
        tmp.write_bytes(raw)
        lock.touch(exist_ok=False)
        try:
            if (path.read_bytes() if path.exists() else None) != original:
                raise ValueError("Another session changed this run. Reload it.")
            os.replace(tmp, path)
            return raw
        finally:
            lock.unlink()
    finally:
        tmp.unlink(missing_ok=True)


def parse_reply(line):
    try:
        item = json.loads(line)
    except json.JSONDecodeError as exc:
        raise InvalidReply(f"Malformed JSON: {exc.msg}") from exc
    required = {"at", "pick", "why"}
    if (
        not isinstance(item, dict)
        or not required <= item.keys()
        or item.keys() - required - {"follow", "control"}
        or ("control" in item and not valid_control(item["control"]))
    ):
        raise InvalidReply("Expected at, pick, why and optional follow or control (0 to 6)")
    return (item["at"], item["pick"], item["why"], item.get("control")), item.get("follow", False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--new", type=int, choices=range(21), metavar="ASCENSION")
    group.add_argument("--reply", nargs=3, metavar=("TOKEN", "ACTION_OR_OK", "WHY"))
    parser.add_argument(
        "--tactics",
        action="store_true",
        help="Consider supported Acrobatics offers and compare fights in Acts I and II",
    )
    parser.add_argument("--deck", action="store_true", help="Adjust A20H deck-building decisions")
    parser.add_argument(
        "--heart", action="store_true", help="Compare sampled moves against the A20 Heart"
    )
    parser.add_argument(
        "--shield", action="store_true", help="Compare sampled moves against A20 Shield and Spear"
    )
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--seed", type=seed_value)
    parser.add_argument("--index", type=seed_value)
    parser.add_argument(
        "--strategy", action="store_true", help="Review deck pivots and boss openings"
    )
    parser.add_argument(
        "--control",
        type=int,
        choices=range(7),
        help="Review this many boss turns including this one, 0 to release",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true", help="New fully automatic baseline")
    mode.add_argument("--focus", action="store_true", help="Skip verified clean combat finishes")
    parser.add_argument(
        "--review-rewards",
        action="store_true",
        help="Also pause at each A20H reward with lookahead",
    )
    parser.add_argument("--follow", action="store_true", help="Review next choice this floor/turn")
    parser.add_argument("--stream", action="store_true", help="Read subsequent replies as JSONL")
    args = parser.parse_args()
    if args.new is None and (args.seed is not None or args.index is not None or args.auto):
        parser.error("--seed, --index and --auto require --new")
    if args.deck and args.new != 20:
        parser.error("--deck requires --new 20 and is preserved on resume")
    if args.shield and args.new != 20:
        parser.error("--shield requires --new 20 and is preserved on resume")
    if args.heart and args.new != 20:
        parser.error("--heart requires --new 20 and is preserved on resume")
    if args.tactics and args.new is None:
        parser.error("--tactics requires --new and is preserved on resume")
    if args.strategy and (args.new is None or args.auto):
        parser.error("--strategy requires interactive --new and is preserved on resume")
    if args.control is not None and not args.reply:
        parser.error("--control requires --reply")
    if args.focus and args.new is None:
        parser.error("--focus requires --new and is preserved on resume")
    if args.review_rewards and (args.new != 20 or args.auto):
        parser.error("--review-rewards requires interactive --new 20 and is preserved on resume")
    if args.follow and not args.reply:
        parser.error("--follow requires --reply")
    torch.set_num_threads(1)
    path = args.session
    original = path.read_bytes() if path.exists() else None
    if args.new is not None:
        if original is not None:
            parser.error("Session exists. Omit --new to resume.")
        if args.seed is None:
            parser.error("--new requires --seed")
        index = args.index if args.index is not None else args.new
        log = initial(
            args.new,
            args.seed,
            index,
            args.auto,
            focus=args.focus,
            review_rewards=args.review_rewards,
            deck=args.deck,
            heart=args.heart,
            shield=args.shield,
        )
    elif original is None:
        parser.error("Session does not exist. Start it with --new and --seed.")
    else:
        log = json.loads(original)
    if args.tactics:
        log["tactics"] = True
    if args.strategy:
        log["strategy"] = True
    game = restore(log)
    policy = None

    def run(reply=None, follow=False):
        nonlocal original, policy
        if policy is None:
            options = {
                mode: True for mode in ("tactics", "deck", "heart", "shield") if log.get(mode)
            }
            policy = Policy(game, **options)
        advance(game, log, policy, reply, follow=follow)
        original = save(path, log, original)

    if args.new is not None:
        run()
    elif args.reply:
        at, choice, why = args.reply
        try:
            run((at, int(choice) if choice.isdecimal() else choice, why, args.control), args.follow)
        except InvalidReply as exc:
            parser.error(str(exc))
    print(json.dumps(brief(game, log), ensure_ascii=False), flush=True)
    if args.stream and not args.verify:
        while "outcome" not in log:
            line = sys.stdin.readline()
            if not line:
                break
            # Never catch model, engine or write errors: the in-memory game may have advanced.
            try:
                run(*parse_reply(line))
                response = brief(game, log)
            except InvalidReply as exc:
                response = {**brief(game, log), "error": str(exc)}
            print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
