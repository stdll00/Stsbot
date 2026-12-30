"""Public turn samples on archived Silent positions."""

import json
from pathlib import Path

import numpy as np
import pytest

from stsbot.a20.copilot_forecast import forecast
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import SOURCE


def position(step, path="experiments/silent-copilot/games.jsonl"):
    with Path(path).open(encoding="utf-8") as f:
        log = json.loads(next(f))
    game = Runs(1, 2026, [int(log["game_seed"])], "silent", ascension=log["ascension"])
    for action in log["actions"][:step]:
        assert not game.step([action])["terminated"][0]
    return game, log["actions"][step]


def first(obs):
    return np.flatnonzero(obs["mask"])[0]


def test_no_damage_finish_does_not_spend_the_reward_potion_or_move_live_state():
    game, move = position(60)
    before = {k: v.copy() for k, v in game.observe().items()}
    report = forecast(game, move, first)
    assert report == {
        "samples": 3,
        "wins": 3,
        "deaths": 0,
        "min_hp": 17,
        "max_hp": 17,
        "hp_lost": False,
        "resource_used": False,
        "stable": True,
        "agreement": True,
        "line": [move],
    }
    assert json.loads(json.dumps(report)) == forecast(game, move, first)
    assert game.env.pool_live == 0
    for k, original in before.items():
        np.testing.assert_array_equal(game.observe()[k], original)
    result = game.step([move])
    assert result["events"][0, game.schema.col("events", "potions_gained")] == 1


def test_random_draws_are_not_certified_by_matching_moves():
    game, move = position(4)
    report = forecast(game, move, first, samples=2)
    assert report["agreement"] and not report["stable"]
    assert report["wins"] == report["deaths"] == 0
    assert report["line"] == [move, 0]
    assert report["min_hp"] == report["max_hp"] == 63


def test_potion_offers_use_independent_reproducible_samples():
    game, move = position(43)

    def choose(obs):
        if obs["mask"][0]:
            return 0
        return min((121, 122, 123), key=lambda a: obs["cards"][SOURCE[a], 0])

    report = forecast(game, move, choose)
    assert report["resource_used"] and not report["agreement"] and not report["stable"]
    assert report["line"] == [move, 121, 0]
    assert report == forecast(game, move, choose)


def test_well_laid_plans_retain_prompt_precedes_fatal_enemy_attack():
    game, move = position(691)
    report = forecast(game, move, lambda obs: 239)
    assert report["line"] == [move, 239]
    assert report["hp_lost"] and report["deaths"] == 3
    assert report["min_hp"] == report["max_hp"] == 0


def test_heart_kill_preserves_terminal_hp():
    game, move = position(1085, "experiments/characters/ascent/silent.jsonl")
    report = forecast(game, move, first)
    assert report["wins"] == 3 and report["deaths"] == 0
    assert report["min_hp"] == report["max_hp"] == 12


def test_reject_unsupported_samples_and_do_not_clear_another_search():
    game, move = position(4)
    assert forecast(game, -1, first) is None
    assert forecast(game, move, first, samples=0) is None
    assert forecast(game, move, lambda obs: -1) is None
    assert game.env.pool_live == 0
    with pytest.raises(ZeroDivisionError):
        forecast(game, move, lambda obs: 1 / 0)
    assert game.env.pool_live == 0
    try:
        slots = game.env.pool_roots([0], [58123])
        assert forecast(game, move, first) is None
        assert game.env.pool_live == 1 and not game.env.pool_stopped(slots)[0]
    finally:
        game.env.pool_clear()
    for name in ("runic_dome", "obs_overflow"):
        col = game.schema.col("scalars", name)
        game.observe()["scalars"][0, col] = 1
        assert forecast(game, move, first) is None
        game.observe()["scalars"][0, col] = 0
