import gzip
import json
from copy import deepcopy
from itertools import islice

import numpy as np
import pytest
from sts_env import eval_seed, train_seed

from scripts.defect_act1 import MODEL
from scripts.defect_city import match_offers, read, weights
from scripts.defect_city import offers as city_offers
from scripts.defect_endgame import SOURCE, apply_spire, collect, credit, progress
from stsbot.a20.defect_act1 import DefectAct1
from stsbot.a20.environment import Runs
from stsbot.a20.heart import terminal_result
from stsbot.a20.route import EVENTS
from stsbot.a20.student import Student


def offers():
    with gzip.open(SOURCE / "parents.jsonl.gz", "rt") as f:
        parents = list(islice(map(json.loads, f), 14))
    with gzip.open(SOURCE / "trials.jsonl.gz", "rt") as f:
        trials = list(islice(map(json.loads, f), 2))
    return parents, trials


def test_replay_all_siblings_and_learn_their_differences_from_skip():
    rows, trials = offers()
    groups = match_offers(rows, trials, 20)
    x, labels = collect(groups)
    assert len(x) == len(labels) > 0
    assert set(labels[:, 0]) <= {r["game_seed"] for r in trials}
    assert [b["card"] for b in groups[0]["branches"]] == ["Reboot", "Core Surge", "Seek", "SKIP"]
    assert credit(groups)["Seek"]["first/gain"] == 1
    assert credit(groups)["Seek"]["first/loss"] == 0
    assert any(weights(groups, label="value").values())
    shifted = deepcopy(groups)
    for b in shifted[0]["branches"]:
        b["value"] += 10
    assert weights(groups, label="value") == weights(shifted, label="value")
    damaged = deepcopy(trials)
    damaged[0]["branches"].pop()
    with pytest.raises(ValueError, match="skip"):
        match_offers(rows, damaged, 20)
    damaged = deepcopy(groups)
    damaged[0]["branches"][0]["actions"].pop()
    with pytest.raises(ValueError, match="continuation"):
        collect(damaged)
    groups[0]["branches"][0]["clear"] = True
    with pytest.raises(ValueError, match="outcome"):
        collect(groups)
    rows[0]["game_seed"] = int(eval_seed(rows[0]["seed"], 0))
    with pytest.raises(ValueError, match="training"):
        match_offers(rows, trials, 20)


def test_replay_same_card_choice_with_and_without_spire_search():
    # One training run, with all its siblings. The policy originally chose skip.
    parent = read(SOURCE / "parents.jsonl.gz")[3166]
    (g,) = city_offers([parent], level=20)
    trial = next(r for r in read(SOURCE / "trials.jsonl.gz") if r["game_seed"] == g["game_seed"])
    assert trial["step"] == len(g["actions"]) == 405
    assert [(b["card"], b["action"]) for b in trial["branches"]] == [
        (b["card"], b["action"]) for b in g["branches"]
    ]
    g["branches"] = trial["branches"]
    groups = [g]
    collect(groups, train_elites=False)
    by_card = {b["card"]: b for b in g["branches"]}
    assert by_card["SKIP"]["action"] == g["prior"]
    assert not by_card["Hyperbeam"]["heart"] and not any(b["clear"] for b in g["branches"])
    tails = [r for r in read(SOURCE / "spire.jsonl.gz") if r["index"] == g["index"]]
    with pytest.raises(ValueError, match="comparison"):
        apply_spire(deepcopy(groups), [dict(tails[0], step=0), *tails[1:]])
    with pytest.raises(ValueError, match="result"):
        apply_spire(deepcopy(groups), [dict(tails[0], hp=999), *tails[1:]])
    with pytest.raises(ValueError):
        apply_spire(deepcopy(groups), tails[:-1])
    apply_spire(groups, tails)
    assert by_card["SKIP"]["heart"] > 0 and not by_card["SKIP"]["clear"]
    assert by_card["Hyperbeam"]["heart"] == 36 and by_card["Hyperbeam"]["clear"]
    assert credit(groups)["Hyperbeam"]["clear/gain"] == 1
    fights = [r for r in read(SOURCE / "heart.jsonl.gz") if r["index"] == g["index"]]
    apply_spire(groups, fights, "heart")
    assert by_card["SKIP"]["clear"] and not by_card["Hyperbeam"]["clear"]
    assert credit(groups)["Hyperbeam"]["clear/loss"] == 1


def test_double_boss_hp_and_shield_outcome_are_separate_from_heart_kill():
    sc = Runs(1, 0, character="defect").schema
    st = sc.alloc_rows(6, ("scalars",))["scalars"]
    s = {c.name: c.offset for c in sc["scalars"].columns}
    st[:, s["act"]] = [3, 3, 4, 4, 4, 4]
    st[:, s["floor"]] = [50, 51, 52, 53, 55, 56]
    st[:, s["hp"]] = [70, 56, 14, 20, 41, 12]
    st[[0, 1, 4, 5], s["decision_kind"]] = sc.code("decision_kind", "COMBAT_TURN")
    first = progress(st[:2], sc, False)
    fourth = progress(st[:5], sc, False)
    heart = progress(st, sc, False)
    assert first["fourth"] == first["heart"] == 0
    assert fourth["fourth"] == 14 and fourth["shield"] == 41 and not fourth["heart"]
    assert first["value"] < fourth["value"] < heart["value"] < progress(st, sc, True)["value"]
    st[2, s["hp"]] += 10
    assert progress(st[:5], sc, False)["value"] > fourth["value"]
    with pytest.raises(ValueError, match="Heart"):
        progress(st[:5], sc, True)


def test_mind_bloom_preserves_healing_only_for_the_eligible_a20_choice():
    game = Runs(5, 0, character="defect")
    policy = DefectAct1(game)
    obs = game.observe()
    state, s = obs["scalars"], policy.rules.s
    state[:, s["act"]] = 3
    state[:, s["ascension"]] = [20, 0, 20, 20, 20]
    state[:, s["decision_kind"]] = game.schema.code("decision_kind", "EVENT")
    state[:, s["event_id"]] = EVENTS.index("MindBloom")
    state[2, s["event_id"]] = EVENTS.index("Living Wall")
    obs["mask"][:] = 0
    obs["mask"][:, 207:210] = 1
    obs["mask"][3, 207] = 0
    before = np.array([208, 208, 208, 208, 209])
    actions = before.copy()
    policy.key_route.apply(obs, np.ones(5, bool), actions)
    np.testing.assert_array_equal(actions, before)
    policy.key_route.keep_healing = True
    policy.key_route.apply(obs, np.ones(5, bool), actions)
    assert actions.tolist() == [207, 208, 208, 208, 209]
    policy.use_pre_heart_policy()
    actions = before.copy()
    policy.key_route.apply(obs, np.ones(5, bool), actions)
    np.testing.assert_array_equal(actions, before)


def test_elite_search_is_scoped_and_preserves_live_world(monkeypatch):
    with gzip.open("experiments/defect-heart/after20.jsonl.gz", "rt") as f:
        row = next(r for r in map(json.loads, f) if r["act"] == 4)
    game = Runs(1, 0, [row["game_seed"]], "defect")
    policy = DefectAct1(game, Student.load(MODEL, "defect"))
    s = policy.rules.s
    active = np.array([True])
    checked = set()
    for action in row["actions"]:
        obs = game.observe()
        state = obs["scalars"][0]
        act = int(state[s["act"]])
        if (
            act in (3, 4)
            and act not in checked
            and state[s["decision_kind"]] == policy.boss.combat
            and state[s["room_kind"]] == policy.boss.elite
            and obs["mask"].sum() > 1
        ):
            before = {k: v.copy() for k, v in obs.items()}
            chosen = np.array([action])
            policy.rollout.endgame(obs, active, chosen)
            assert obs["mask"][0, chosen[0]] and game.env.pool_live == 0
            for k, v in game.observe().items():
                np.testing.assert_array_equal(v, before[k])
            called = []
            with monkeypatch.context() as m:
                m.setattr(policy.rollout, "endgame", lambda *args, calls=called: calls.append(True))
                policy.apply(obs, active, ~active, chosen)
                assert not called
                policy.use_endgame_policy()
                obs["scalars"][0, s["incoming_max"]] = 0
                if act == 3:
                    state[s["incoming_max"]] = state[s["hp"]] + state[s["block"]]
                    policy.apply(obs, active, ~active, chosen)
                    assert not called
                    policy.elite_search = True
                    state[s["incoming_max"]] -= 1
                    policy.apply(obs, active, ~active, chosen)
                    assert not called
                    state[s["incoming_max"]] += 1
                policy.apply(obs, active, active, chosen)
                assert not called
                state[s["ascension"]] = 0
                policy.apply(obs, active, ~active, chosen)
                assert not called
                state[s["ascension"]] = 20
                policy.apply(obs, active, ~active, chosen)
                assert called
                policy.use_pre_heart_policy()
                policy.apply(obs, active, ~active, chosen)
                assert len(called) == 1
            obs["scalars"][:] = before["scalars"]
            checked.add(act)
            policy = DefectAct1(game, policy.rollout.student)
        if len(checked) == 2:
            break
        game.step([action])
    assert checked == {3, 4}


def test_training_win_is_legal_from_neow_and_heart_search_respects_lethals(monkeypatch):
    (r,) = read(SOURCE / "training-win.jsonl.gz")
    assert r["seed_type"] == "train" and r["ascension"] == 20
    assert r["game_seed"] == train_seed(r["seed"], 0, r["index"])
    assert r["actions"][405] == 240  # The standard choice on this offer is skip.
    game = Runs(1, r["seed"], [r["game_seed"]], "defect")
    policy = DefectAct1(game, Student.load(MODEL, "defect"))
    s = policy.rules.s
    active = np.array([True])
    called = []
    monkeypatch.setattr(policy.rollout, "_compare", lambda *args: called.append(args[-1]))
    for i, action in enumerate(r["actions"]):
        obs = game.observe()
        assert obs["mask"][0, action]
        state = obs["scalars"][0]
        if (
            state[s["floor"]] == 56
            and state[s["decision_kind"]] == policy.boss.combat
            and obs["mask"].sum() > 1
            and not called
        ):
            chosen = np.array([action])
            policy.apply(obs, active, ~active, chosen)
            assert not called
            policy.use_endgame_policy()
            policy.apply(obs, active, active, chosen)
            assert not called
            policy.apply(obs, active, ~active, chosen)
            assert called == ["heart"]
            policy.use_spire_policy()
            policy.apply(obs, active, ~active, chosen)
            assert called == ["heart"]
        result = game.step([action])
        assert bool(result["terminated"][0]) == (i == len(r["actions"]) - 1)
    assert called == ["heart"]
    actual = terminal_result(game, 0, state, result)
    assert actual["heart_killed"] and actual["hp"] == 4
    assert all(actual[k] == r[k] for k in actual)
