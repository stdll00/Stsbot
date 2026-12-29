"""Replay the real Silent decisions that motivated strategy review."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts import silent_copilot as pilot
from stsbot.a20.copilot_strategy import evaluate

DATA = Path("experiments/silent-strategy")


def offer(counts, *, names=("Acrobatics", "Terror", ""), energy=3, relics=()):
    return {
        "act": 1,
        "energy_master": energy,
        "counts": counts,
        "relics": relics,
        "choices": [121, 122, 240],
        "names": names,
        "up": [1, 0, 0],
    }


def test_context_is_not_an_unconditional_pick():
    row = offer({})
    both = evaluate(row, 240)
    assert both["proposal"] == 240 and len(both["candidates"]) == 2
    assert both["candidates"][0]["upgraded"]
    assert evaluate(offer({"Acrobatics": 1, "Terror": 1}), 240) is None
    again = evaluate(offer({"Acrobatics": 1, "Terror": 1}, relics=["HoveringKite"]), 240)
    assert again["proposal"] == 121 and again["discard_payoffs"] == ["HoveringKite"]
    early = offer({}, names=["Acrobatics", "Sucker Punch", ""])
    early["up"][0] = 0
    assert evaluate(early, 122)["proposal"] == 122
    early["counts"]["Underhanded Strike"] = 1
    assert evaluate(early, 122)["proposal"] == 121
    assert evaluate(early, 207)["proposal"] == 207
    assert evaluate(offer({}, names=["Night Terror", "Slice", ""]), 240) is None


def live(index):
    with (DATA / "live.jsonl").open(encoding="utf8") as f:
        return next(r for r in map(json.loads, f) if r["index"] == index and r.get("strategy"))


def before(log, step):
    game = pilot.restore(pilot.initial(20, log["seed"], log["index"]))
    for move in log["actions"][:step]:
        assert not pilot.apply(game, move)
    return game


def test_live_runs_and_replayed_pivots():
    log = live(21)
    assert pilot.restore(log).result(0)["floor"] == 24
    picks = [r for r in log["reviews"] if r["reason"] == "deck_pivot"]
    assert [r["pivot"]["candidates"][0]["card"] for r in picks] == ["Terror", "Acrobatics"]
    assert all(r["choice"] != r["proposal"] == r["pivot"]["wave7"] for r in picks)
    picks[1]["pivot"]["proposal"] = 999
    with pytest.raises(ValueError, match="pivot"):
        pilot.restore(log)


@pytest.mark.parametrize(
    "index,step,reason", [(20, 80, "scarce_potion"), (21, 343, "discard_refund")]
)
def test_recheck_before_spending_a_saved_potion_or_losing_the_refund(index, step, reason):
    log = live(index)
    game = before(log, step)
    obs = pilot.current(game)
    prior = [r for r in log["reviews"] if r["step"] < step]
    move, scores = pilot.Policy(game).suggest()
    assert pilot.Gate(game.schema).reason(obs, move, scores, prior) is None
    gate = pilot.Gate(game.schema, strategy=True)
    assert gate.reason(obs, move, scores, prior) == reason
    if reason == "discard_refund":
        obs["scalars"][gate.s["discarded_this_turn"]] = 0
        assert gate.reason(obs, move, scores, prior) is None


@pytest.mark.parametrize(
    "index,step,reason",
    [
        (22, 286, "card_duplicate"),
        (24, 112, "heavy_attack"),
        (21, 201, "deck_pivot"),
        (21, 117, "deck_pivot"),
    ],
)
def test_advance_stops_on_actual_choice(index, step, reason):
    old = live(index)
    game = before(old, step)
    log = {**pilot.initial(20, old["seed"], index, focus=True), "strategy": True}
    log["actions"] = old["actions"][:step]
    for key in ("reviews", "finishes"):
        log[key] = [r for r in old[key] if r["step"] < step]
    log["forced"] = [i for i in old["forced"] if i < step]
    pilot.advance(game, log, pilot.Policy(game))
    assert log["pending"]["step"] == step and log["pending"]["reason"] == reason
    pilot.restore(log)
    if step == 117:
        assert log["pending"]["pivot"]["proposal"] == 123
        assert pilot.decide(game, log, pilot.token(log), "ok", "keep wave7") == 240


def test_acrobatics_instead_of_defend_can_escape_lethal():
    # Same actual deck and draws, one decision changed, then the same wave7 policy.
    log = live(22)
    step = 397
    choice = next(r for r in log["reviews"] if r["step"] == step)
    assert choice["reason"] == "lethal_threat" and "Acrobatics" in choice["action"]
    for intervene, floor in [(False, 27), (True, 30)]:
        game = before(log, step)
        policy = pilot.Policy(game)
        move, _ = policy.suggest()
        assert choice["proposal"] == move and "Defend_G" in choice["suggested"]
        if intervene:
            move = choice["choice"]
        while not pilot.apply(game, move):
            move, _ = policy.suggest()
        assert game.result(0)["floor"] == floor


def heart():
    # The imported prefix predates strategy review. The first fresh decision is
    # the Gambling Chip, before the first card can be played.
    case = json.loads((DATA / "heart.json").read_bytes())
    source = DATA.parent / "silent-double/fresh/combined.jsonl.gz"
    with gzip.open(source, "rt", encoding="utf8") as f:
        row = next(r for r in map(json.loads, f) if r["index"] == case["index"])
    log = {**pilot.initial(20, case["seed"], case["index"]), "strategy": True}
    assert row["game_seed"] == log["game_seed"] and row["outcome"] == "DEATH"
    game = pilot.restore(log)
    for i, a in enumerate(row["actions"][: case["start"]]):
        if np.count_nonzero(pilot.current(game)["mask"]) == 1:
            log["forced"].append(i)
        assert not pilot.apply(game, a)
        log["actions"].append(a)
    policy = pilot.Policy(game)
    pilot.advance(game, log, policy)
    assert log["pending"]["reason"] == "boss_opening"
    assert pilot.brief(game, log)["decision"] == "HAND_SELECT"
    return game, log, policy, case


def test_control_through_last_retain_then_automatic_heart_win():
    game, log, policy, case = heart()
    for group in case["moves"]:
        for a in group["actions"]:
            checkpoint = log["pending"]
            first = not log["reviews"]
            assert checkpoint["turn"] == group["turn"]
            assert checkpoint["boss_until"] == (0 if first else 6)
            reply = (pilot.token(log), a, group["why"], 6 if first else None)
            pilot.advance(game, log, policy, reply)
            if len(log["reviews"]) == 54:
                assert pilot.brief(game, log)["purpose"] == "RETAIN"
                log = json.loads(json.dumps(log))
                game = pilot.restore(log)
                policy = pilot.Policy(game)
    assert len(log["reviews"]) == 55
    assert log["heart_killed"] and log["hp"] == 9 and not log["illegal_actions"]
    assert pilot.restore(log).result(0) == game.result(0)
    missing = deepcopy(log)
    del missing["reviews"][12]
    with pytest.raises(ValueError, match="Missing boss review"):
        pilot.restore(missing)
    log["reviews"][1]["boss_until"] = 10
    with pytest.raises(ValueError, match="boss window"):
        pilot.restore(log)


def test_control_can_be_released_and_invalid_replies_do_not_mutate():
    game, log, policy, _ = heart()
    first = deepcopy(log)
    for n in (True, -1, 7, "2", 1.0):
        with pytest.raises(pilot.InvalidReply):
            pilot.advance(game, log, policy, (pilot.token(log), "ok", "test", n))
        assert log == first
    pilot.advance(game, log, policy, (pilot.token(log), "ok", "start", 2))
    reply = {"at": pilot.token(log), "pick": "ok", "why": "release", "control": 0}
    parsed, follow = pilot.parse_reply(json.dumps(reply))
    pilot.advance(game, log, policy, parsed, follow=follow)
    assert len(log["reviews"]) == 2 and log["outcome"] == "DEATH"
    pilot.restore(log)


def test_mode_is_optional_and_cannot_control_neow():
    log = {**pilot.initial(20, 111, 2), "strategy": True}
    with pytest.raises(ValueError, match="strategy mode"):
        pilot.restore(dict(log, automatic_only=True))
    game = pilot.restore(log)
    pilot.advance(game, log, pilot.Policy(game))
    assert log["pending"]["reason"] == "neow"
    with pytest.raises(pilot.InvalidReply, match="control"):
        pilot.decide(game, log, pilot.token(log), "ok", "x", 1)
    assert not log["reviews"]
    with pytest.raises(pilot.InvalidReply):
        pilot.parse_reply('{"at":"x","pick":"ok","why":"x","control":null}')
