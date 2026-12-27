from copy import deepcopy

import numpy as np
import pytest
from sts_env import train_seed

from scripts.defect_act1 import MODEL
from scripts.defect_city import read
from scripts.defect_endgame import SOURCE
from scripts.train_defect_fight import labels, samples
from stsbot.a20.defect_act1 import DefectAct1
from stsbot.a20.defect_boss import MODELS
from stsbot.a20.defect_fight import FightCost, FightState
from stsbot.a20.environment import Runs
from stsbot.a20.student import Student
from stsbot.a20.tactics import VERB


def test_net_loss_is_per_battle_and_skips_boss_and_hand_selections():
    game = Runs(1, 0, character="defect")
    schema = game.schema
    features = FightState(schema)
    s = features.s
    st = np.repeat(game.observe()["scalars"], 11, axis=0)
    st[:, s["act"]] = 2
    st[:, s["floor"]] = [20] * 6 + [33] * 2 + [36] * 3
    st[:, s["turn"]] = [1, 1, 1, 2, 3, 0, 1, 0, 1, 1, 2]
    st[:, s["hp"]] = [37, 37, 37, 29, 24, 30, 30, 12, 12, 12, 7]
    st[:, s["decision_kind"]] = schema.code("decision_kind", "COMBAT_TURN")
    st[[1, 5, 7], s["decision_kind"]] = 0
    st[:, s["room_kind"]] = features.elite
    st[6, s["room_kind"]] = features.boss
    moves = np.full(len(st), np.flatnonzero(VERB == "PLAY")[0])
    moves[[0, 3, 6, 9]] = np.flatnonzero(VERB == "USE_POTION")[0]
    (first, y), (second, z) = labels(st, moves, features, schema)
    assert first.tolist() == [0, 3, 4]
    assert second.tolist() == [8, 10]
    np.testing.assert_allclose(
        y * [20, 1, 1, 10, 4], [[7, 0, 2, 8, 2], [-1, 0, 1, 5, 1], [-6, 0, 0, -6, 0]]
    )
    np.testing.assert_allclose(z * [20, 1, 1, 10, 4], [[12, 1, 1, 5, 1], [7, 1, 0, 7, 0]])


def test_fight_examples_group_by_seed_and_validate_outcome():
    seed = int(train_seed(8201147, 0, 0))
    r = read(SOURCE / "parents.jsonl.gz")[0]
    assert r["game_seed"] == seed
    records = [(seed, [], r["actions"], r["outcome"])]
    (entry,) = samples(records)
    x, y, owner = entry
    assert len(y) == len(x) > 5 and set(owner) == {seed}
    assert not y[:, 1].any()
    assert np.isfinite(
        FightCost.load(MODELS / "planner" / "fight.npz").cost(x.astype(np.float32))
    ).all()
    with pytest.raises(ValueError, match="terminal label"):
        list(samples([(seed, [], r["actions"], "DEATH")]))


def test_fight_rollout_is_public_legal_and_preserves_confirmed_wins(monkeypatch):
    (r,) = read(SOURCE / "training-win.jsonl.gz")
    game = Runs(1, 0, [r["game_seed"]], "defect")
    policy = DefectAct1(game, Student.load(MODEL, "defect"))
    features = FightState(game.schema)
    s = features.s
    active = np.ones(1, bool)
    for action in r["actions"]:
        obs = game.observe()
        st = obs["scalars"][0]
        if (
            st[s["act"]] == 2
            and st[s["decision_kind"]] == policy.boss.combat
            and st[s["room_kind"]] != policy.boss.boss
            and obs["mask"].sum() > 2
        ):
            break
        game.step([action])
    else:
        pytest.fail("missing Act 2 encounter")
    public = deepcopy(obs)
    public["cards"] = public["cards"][:, ::-1].copy()
    np.testing.assert_allclose(features(public, [0]), features(obs, [0]), atol=1e-6)
    chosen = np.array([action])
    policy.fight_search = True
    policy.apply(obs, active, active, chosen)
    assert chosen[0] == action and policy.rollout.fight is None
    before = deepcopy(obs)
    policy.apply(obs, active, ~active, chosen)
    assert policy.rollout.fight is not None and obs["mask"][0, chosen[0]]
    for name, table in before.items():
        np.testing.assert_array_equal(game.observe()[name], table)
    calls = []
    monkeypatch.setattr(policy.rollout, "_compare", lambda *args: calls.append(args[-1]))
    policy.apply(obs, active, ~active, chosen)
    assert calls == ["fight"]
    for col, val in (("ascension", 0), ("act", 1)):
        st[s[col]] = val
        policy.apply(obs, active, ~active, chosen)
        st[s[col]] = before["scalars"][0, s[col]]
    policy.use_pre_heart_policy()
    policy.apply(obs, active, ~active, chosen)
    assert calls == ["fight"]
