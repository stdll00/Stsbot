import argparse
import gzip
import json

import numpy as np
import pytest
import torch

from scripts.defect_act1 import MODEL, batch, finish
from scripts.defect_credit import fit, validate
from stsbot.a20.defect_act1 import MONSTERS, BossSearch, confirmed_wins, reward
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.student import Student


def position(seed, actions):
    game = Runs(1, 0, [seed], "defect")
    for a in actions:
        assert not game.step([a])["terminated"][0]
    return game


@pytest.mark.parametrize(("suffix", "won"), [("heart", False), ("win", True)])
def test_heart_target_counts_a_kill_and_rejects_a_loss_on_the_same_seed(suffix, won):
    with open(f"experiments/characters/adaptive/defect-{suffix}.jsonl") as f:
        record = json.loads(next(f))
    actions = record["actions"]
    game = position(record["game_seed"], actions[:-1])
    policy = SmallPolicy(game, Student.load(MODEL, "defect"), "keys")
    (row,) = finish(
        game, policy, [{"actions": actions[:-1]}], np.array(actions[-1:], dtype=np.int32), target=4
    )
    assert row["last_encounter"] == "The Heart"
    assert row["act"] == 4 and row["keys"] == 3
    assert row["clear"] is won
    assert row["heart_killed"] == record["heart_killed"] == int(won)
    assert row["actions"] == actions and row["outcome"] == record["outcome"]


def test_two_lightning_hits_overcome_block_but_one_strike_cannot():
    game = position(15033927686116026482, [207, 208, 107, 78, 239, 209, 1, 71, 22, 2, 1, 16, 8])
    # 8 HP, 5 block. Dualcast evokes twice.
    assert game.observe()["monsters"][0, 0, [3, 5]].tolist() == [8, 5]
    assert np.flatnonzero(confirmed_wins(game, np.array([True]))).tolist() == [22]
    assert game.step([22])["events"][0, game.schema.col("events", "combat_won")]

    game = position(
        14647255193281289530,
        [207, 209, 207, 207, 22, 22, 2, 9, 9, 0, 9, 8, 207, 123, 239, 207, 22, 3, 15, 0, 8],
    )
    # 3 HP behind 9 block. A six damage Strike is not lethal.
    assert not confirmed_wins(game, np.array([True])).any()
    assert not game.step([16])["events"][0, game.schema.col("events", "combat_won")]


def test_three_card_win_rechecks_every_play_and_preserves_live_state():
    game = position(
        16298737993488142243,
        [207, 209, 207, 207, 29, 2, 2, 8, 22, 8, 22, 207, 123, 239, 208, 30, 0, 15, 22, 15, 0],
    )
    before = {k: v.copy() for k, v in game.observe().items()}
    assert not confirmed_wins(game, np.array([False])).any()
    assert np.flatnonzero(confirmed_wins(game, np.array([True]))).tolist() == [2, 9, 23]
    for k, v in game.observe().items():
        np.testing.assert_array_equal(v, before[k])
    assert game.env.pool_live == 0
    model = Student.load("models/a20/defect/keyed.npz", "defect")
    policy = SmallPolicy(game, model, "defect-act1")
    for step in range(3):
        result = game.step(policy.actions(np.array([True]))[0])
        assert not result["events"][0, game.schema.col("events", "hp_lost")]
        assert bool(result["events"][0, game.schema.col("events", "combat_won")]) == (step == 2)


def test_credit_is_paired_and_skip_is_a_legal_competitor():
    game = position(
        7035786201813485553, [207, 208, 107, 239, 208, 8, 2, 0, 15, 15, 15, 0, 2, 2, 208]
    )
    obs = game.observe()
    groups = [
        {
            "ascension": 20,
            "branches": [{"card": "Cold Snap", "clear": win}, {"card": "SKIP", "clear": skip}],
        }
        for win, skip in [(True, False), (True, True), (False, False)]
    ]
    params = fit(groups)
    assert params["pairs"]["Cold Snap"] == [1, 2, 0]
    assert reward(obs, 0, 240, params["gain"]) == 240
    assert reward(obs, 0, 240, {"Cold Snap": 0.09}) == 123
    assert reward(obs, 0, 123, {"Cold Snap": -0.06, "Leap": -0.09, "Coolheaded": -0.1}) == 240
    obs["mask"][0, 240] = 0
    assert reward(obs, 0, 123, {"Leap": 0.12}) == 123


def test_real_fork_round_trip_rejects_incomplete_and_tampered_groups():
    threads = torch.get_num_threads()
    try:
        rows = batch((argparse.Namespace(mode="collect", level=20, seed=98003), [0]))
    finally:
        torch.set_num_threads(threads)
    validate(rows)
    with pytest.raises(ValueError, match="seed"):
        validate(rows * 2)
    branch = rows[0]["branches"][0]
    branch["clear"] = not branch["clear"]
    with pytest.raises(ValueError, match="outcome"):
        validate(rows)
    rows[0]["branches"].pop()
    with pytest.raises(ValueError, match="offer"):
        validate(rows)


def test_boss_priorities_are_encounter_specific():
    games = Runs(2, 0, character="defect")
    plan = BossSearch(games)
    obs = games.observe()
    monsters = obs["monsters"]
    monsters[:, :2, 0] = [MONSTERS.index("Donu"), MONSTERS.index("Deca")]
    monsters[:, :2, plan.hp_col] = [[10, 60], [60, 10]]
    assert plan._potential(obs)[0] > plan._potential(obs)[1]
    monsters[:, :2, 0] = [MONSTERS.index("TheCollector"), MONSTERS.index("TorchHead")]
    assert plan._potential(obs)[0] < plan._potential(obs)[1]


def test_automaton_avoids_a_fatal_play_but_leaves_safe_pass_alone():
    with gzip.open("experiments/defect-act1/late-off.jsonl.gz", "rt") as f:
        row = next(r for r in map(json.loads, f) if r["index"] == 46)
    game = Runs(1, 0, [row["game_seed"]], "defect", ascension=0)
    for a in row["actions"][:388]:
        game.step([a])
    planner = BossSearch(game)
    active = np.array([True])
    assert planner.threatened(active, np.array([1]))[0]
    assert not planner.threatened(active, np.array([0]))[0]
    assert planner.plan(active)[0] == 0
    assert game.env.pool_live == 0
    assert not game.step([0])["terminated"][0]
