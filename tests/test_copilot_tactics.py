"""Regression cases for the optional Silent fight comparisons."""

import gzip
import json

import numpy as np
import pytest
from test_copilot_strategy import DATA, before, live, offer

from scripts import silent_copilot as pilot
from stsbot.a20.copilot_strategy import evaluate, tactical_pick
from stsbot.a20.silent_rescue import SilentRescue


def test_only_supported_first_acrobatics_can_replace_a_pass():
    def pick(deck, energy=3, prior=240):
        row = offer(deck, energy=energy, names=("Acrobatics", "Sucker Punch", ""))
        return tactical_pick(evaluate(row, prior))

    assert pick({"Underhanded Strike": 1}) == 121
    assert pick({"Blade Dance": 2}, energy=4) == 121
    assert pick({"Blade Dance": 2}) == 240
    assert pick({"Blade Dance": 1}, energy=4) == 240
    assert pick({"Tactician": 1, "Acrobatics": 1}) == 240
    assert pick({"Underhanded Strike": 1}, prior=122) == 122
    assert tactical_pick(evaluate(offer({"Tactician": 1}), 240)) == 240


@pytest.mark.parametrize(
    "index,step,card", [(22, 397, "Acrobatics"), (21, 212, "Underhanded Strike")]
)
def test_sampled_alternative_matches_live_intervention_without_advancing(index, step, card):
    log = live(index)
    game = before(log, step)
    original = {k: v.copy() for k, v in pilot.current(game).items()}
    prior, raw = pilot.Policy(game).suggest()
    policy = pilot.Policy(game, tactics=True)
    move, scores = policy.suggest()
    plan = policy.last_plan
    assert move == plan["pick"] == log["actions"][step] != prior
    assert card in pilot.action_name(original, game.schema, move)
    assert plan["prior"] == plan["actions"][0] == prior
    assert scores == raw
    baseline, selected = plan["totals"][0], plan["totals"][plan["actions"].index(move)]
    if card == "Acrobatics":
        assert "Defend_G" in pilot.action_name(original, game.schema, prior)
        assert selected[0] > baseline[0] == 0
    else:
        assert selected[0] == baseline[0]
        assert selected[1] > baseline[1] and selected[2] <= baseline[2]

    assert policy.suggest()[0] == move and policy.last_plan == plan
    assert not game.env.pool_live
    for k, v in pilot.current(game).items():
        np.testing.assert_array_equal(v, original[k])


def test_tied_refund_keeps_proposal_and_review():
    log = live(21)
    game = before(log, 343)
    prior, _ = pilot.Policy(game).suggest()
    policy = pilot.Policy(game, tactics=True)
    move, scores = policy.suggest()
    obs = pilot.current(game)
    decision = policy.tactics.decision(obs, prior, scores)
    assert any(
        "Underhanded Strike" in pilot.action_name(obs, game.schema, a) for a in decision.actions
    )
    assert move == prior and policy.last_plan is None
    gate = pilot.Gate(game.schema, strategy=True)
    previous = [r for r in log["reviews"] if r["step"] < 343]
    assert gate.reason(obs, move, scores, previous) == "discard_refund"


def test_planner_skips_hidden_intents_overflow_and_late_acts():
    game = before(live(22), 397)
    policy = pilot.Policy(game, tactics=True)
    prior, scores = pilot.Policy(game).suggest()
    obs = pilot.current(game)
    planner = policy.tactics
    assert planner.decision(obs, prior, scores) is not None
    for field, value in (("runic_dome", 1), ("obs_overflow", 1), ("act", 3), ("act", 4)):
        state = obs["scalars"].copy()
        state[planner.s[field]] = value
        assert planner.decision(dict(obs, scalars=state), prior, scores) is None


def test_turn_ended_before_retain_is_not_a_survived_attack():
    with gzip.open(DATA / "games.jsonl.gz", "rt", encoding="utf8") as stream:
        row = next(r for r in map(json.loads, stream) if r["index"] == 11)
    game = pilot.Runs(1, 2026, [int(row["game_seed"])], "silent", ascension=20)
    for move in row["actions"][:164]:
        assert not pilot.apply(game, move)
    rescue = SilentRescue(game, lambda obs: row["actions"][165], ascension=20)
    obs = pilot.current(game)
    assert rescue.eligible(obs)
    turn = int(obs["scalars"][rescue.s["turn"]])
    for enabled in (False, True):
        rescue.through_retain = enabled
        try:
            assert rescue._fatal(row["actions"][164], turn) is enabled
        finally:
            game.env.pool_clear()
