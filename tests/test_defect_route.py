import gzip
import json

import numpy as np
import pytest

from scripts.defect_act1 import MODEL
from stsbot.a20.defect_act1 import DefectAct1
from stsbot.a20.defect_route import CAMP
from stsbot.a20.environment import Runs
from stsbot.a20.student import Student
from stsbot.a20.tactics import MARK_OF_THE_BLOOM, SOURCE


def test_early_key_needs_health_and_reachability_and_keeps_existing_route():
    game = Runs(7, 0, character="defect", ascension=0)
    policy = DefectAct1(game)
    obs = game.observe()
    s, p = policy.rules.s, policy.key_route.path
    state = obs["scalars"]
    state[:, s["decision_kind"]] = policy.key_route.map
    state[:, s["act"]] = 1
    state[:, s["max_hp"]] = 70
    state[:, s["hp"]] = 35
    state[1, s["hp"]] = 34
    state[2, s["ascension"]] = 20
    state[3, s["emerald_key"]] = 1
    obs["mask"][:] = 0
    obs["mask"][:, 207:210] = 1
    obs["mask"][4, 208:210] = 0
    paths = obs["paths"]
    paths[:] = 0
    paths[:, 1:4, p["green_key"]] = [2, 1, 1]
    paths[:, SOURCE[209] + 1, p["end_rest_max"]] = 2
    paths[5, 1, p["green_key"]] = 1
    actions = np.full(7, 207)
    active = np.arange(7) != 6
    policy.apply(obs, active, np.zeros(7, bool), actions)
    assert actions.tolist() == [209, 207, 207, 207, 207, 207, 207]
    policy.use_deck_policy()
    actions[:] = 207
    policy.apply(obs, active, np.zeros(7, bool), actions)
    assert (actions == 207).all()
    assert policy.builder is not None and policy.rare_gain


def test_beyond_takes_safe_route_without_losing_last_emerald_path():
    game = Runs(2, 0, character="defect")
    policy = DefectAct1(game)
    obs = game.observe()
    s, p = policy.rules.s, policy.key_route.path
    obs["scalars"][:, s["decision_kind"]] = policy.key_route.map
    obs["scalars"][:, s["act"]] = 3
    obs["scalars"][:, s["emerald_key"]] = [0, 1]
    obs["mask"][:] = 0
    obs["mask"][:, 207:209] = 1
    paths = obs["paths"]
    paths[:] = 0
    paths[:, 1:3, p["green_key"]] = [1, 2]
    paths[:, 1:3, p["symbol"]] = [game.schema.code("room_symbol", k) for k in ("EMERALD", "REST")]
    actions = np.array([208, 207])
    policy.key_route.apply(obs, np.ones(2, bool), actions)
    assert actions.tolist() == [207, 208]


def test_beyond_fires_save_recall_for_healthy_fire_or_last_chance():
    game = Runs(6, 0, character="defect")
    policy = DefectAct1(game)
    obs = game.observe()
    state, s = obs["scalars"], policy.rules.s
    state[:, s["decision_kind"]] = policy.key_route.camp
    state[:, s["act"]] = 3
    state[:, s["floor"]] = [40, 40, 49, 49, 49, 40]
    state[:, s["max_hp"]] = 70
    state[:, s["hp"]] = [56, 57, 10, 10, 10, 40]
    state[:, s["ruby_key"]] = [0, 0, 0, 1, 1, 0]
    obs["mask"][:] = 0
    obs["mask"][:, 207:210] = 1
    obs["options"][:, :3, 1] = [
        CAMP.index(k) for k in ("RestOption", "SmithOption", "RecallOption")
    ]
    obs["relics"][4, 0, 0] = MARK_OF_THE_BLOOM
    obs["mask"][5, 207] = 0
    actions = np.full(6, 208)
    policy.apply(obs, np.ones(6, bool), np.zeros(6, bool), actions)
    assert actions.tolist() == [207, 209, 209, 207, 208, 208]


def test_late_lookahead_respects_certain_wins_and_leaves_real_boss_fights_untouched():
    with gzip.open("experiments/defect-deck/scale20.jsonl.gz", "rt") as f:
        row = next(r for r in map(json.loads, f) if r["floor"] >= 51)
    game = Runs(1, 0, [row["game_seed"]], "defect")
    policy = DefectAct1(game, Student.load(MODEL, "defect"))
    s = policy.rules.s
    active = np.array([True])
    floors = set()
    for action in row["actions"]:
        obs = game.observe()
        state = obs["scalars"][0]
        floor = state[s["floor"]]
        if (
            floor in (33, 50, 51)
            and floor not in floors
            and state[s["decision_kind"]] == policy.boss.combat
            and obs["mask"].sum() > 1
        ):
            before = {k: v.copy() for k, v in obs.items()}
            choices = np.array([action])
            models = set(policy.rollout.models)
            policy.apply(obs, active, active, choices)
            assert choices[0] == action
            assert set(policy.rollout.models) == models
            policy.rollout.apply(obs, active, choices)
            assert ("city" if floor == 33 else "double") in policy.rollout.models
            assert obs["mask"][0, choices[0]]
            assert game.env.pool_live == 0
            for k, v in game.observe().items():
                np.testing.assert_array_equal(v, before[k])
            floors.add(floor)
        if len(floors) == 3:
            break
        game.step([action])
    assert floors == {33, 50, 51}
    policy.use_deck_policy()
    assert policy.rollout is None


def test_rollout_releases_roots_even_if_scoring_raises(monkeypatch):
    game = Runs(1, 0, character="defect")
    profile = DefectAct1(game, Student.load(MODEL, "defect")).rollout

    def fail(*args):
        raise RuntimeError("failure")

    monkeypatch.setattr(profile, "_values", fail)
    with pytest.raises(RuntimeError, match="failure"):
        profile._compare(game.observe(), np.array([0]), np.array([207]), "city")
    assert game.env.pool_live == 0


def test_equivalent_rollouts_tie_break_by_action_and_keep_close_prior(monkeypatch):
    game = Runs(1, 0, character="defect")
    planner = DefectAct1(game, Student.load(MODEL, "defect")).rollout
    obs = game.observe()
    obs["mask"][:] = 0
    obs["mask"][0, 207:210] = 1
    scores = np.array([1.0, 1.0000001, 0.9])
    monkeypatch.setattr(planner, "_values", lambda *args: np.repeat(scores, planner.trials))
    choices = np.array([209])
    planner._compare(obs, np.array([0]), choices, "city")
    assert choices[0] == 207
    scores[2] = 0.99
    choices[0] = 209
    planner._compare(obs, np.array([0]), choices, "city")
    assert choices[0] == 209


def test_a0_rollout_only_targets_time_eater(monkeypatch):
    game = Runs(5, 0, character="defect", ascension=0)
    planner = DefectAct1(game, Student.load(MODEL, "defect")).rollout
    obs = game.observe()
    obs["scalars"][:, planner.s["floor"]] = [50, 50, 50, 50, 33]
    obs["scalars"][:, planner.s["act_boss_id"]] = [
        planner.time_eater,
        0,
        planner.time_eater,
        planner.time_eater,
        0,
    ]
    obs["mask"][:] = 0
    obs["mask"][:, 207:209] = 1
    obs["mask"][2, 208] = 0
    calls = []
    monkeypatch.setattr(
        planner, "_compare", lambda obs, slots, chosen, name: calls.append((name, slots.tolist()))
    )
    planner.apply(obs, np.array([True, True, True, False, True]), np.full(5, 207))
    assert calls == [("double", [0])]
