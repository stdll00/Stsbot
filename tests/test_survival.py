"""Policy changes should not depend on privileged state or a recording lookup."""

import numpy as np
import pytest
from sts_env._native import EnvEpisode

from stsbot.a20 import heart, review
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.rescue import END
from stsbot.a20.survival import Survival
from stsbot.a20.survival_audit import first_change


@pytest.fixture(scope="module")
def losses():
    return {r["index"]: r for r in heart.read_records([review.SOURCE], review.MODEL)}


def before(record, step):
    game = Runs(1, record["seed"])
    ep = EnvEpisode(CONFIG, record["game_seed"])
    for a in record["actions"][:step]:
        ep.step(a)
    review.restore(game, ep)
    return game


@pytest.mark.parametrize(
    ("index", "reason"), [(10012, "stall"), (14500, "skull"), (18870, "regret")]
)
def test_survival_matches_audited_action(losses, index, reason):
    r = losses[index]
    step = len(r["actions"]) - (1 if reason == "stall" else 2)
    game = before(r, step)
    policy = Survival(game, lambda *_: r["actions"][step])
    obs = review.snapshot(game)
    actual = policy(obs, int(obs["scalars"][policy.s["decision_kind"]]))
    assert actual == (210 if reason == "skull" else END)
    assert first_change(r) == (step, reason)
    assert game.env.pool_live == 0


def test_healthy_move_stays_in_control_of_the_model(losses, monkeypatch):
    record = losses[11144]
    i = 1273
    game = before(record, i)
    obs = review.snapshot(game)
    candidate = record["actions"][i]
    policy = Survival(game, lambda *_: candidate)
    roots = game.env.pool_roots
    called = []

    def checked(env, slots, seeds, **kwargs):
        assert len(np.unique(seeds)) == len(slots) == 3
        called.append(True)
        return roots(slots, seeds, **kwargs)

    monkeypatch.setattr(type(game.env), "pool_roots", checked)
    assert policy(obs, policy.planner.combat) == candidate
    assert called and game.env.pool_live == 0
    obs["scalars"][policy.s["runic_dome"]] = 1
    assert not policy.candidates(obs["scalars"])
    assert policy(obs, policy.planner.combat) == candidate
    assert len(called) == 1


def test_paired_survival_report_includes_regressions_and_key_baseline():
    import csv

    folder = review.SOURCE.parent.parent / "survival"
    records = heart.read_records(
        [folder / "survival.jsonl.gz"], review.MODEL, 2026, character="ironclad"
    )
    with (folder / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["index"]) for r in rows] == list(range(10000, 20000))
    assert [r["index"] for r in records] == [int(r["index"]) for r in rows if r["reason"]]
    for r in rows:
        if not r["reason"]:
            assert r["keys"] == r["survival"]
    for r in records:
        item = rows[r["index"] - 10000]
        assert int(item["game_seed"]) == r["game_seed"]
        assert item["reason"] == r["intervention"]["reason"]
        assert int(item["survival"]) == r["heart_killed"]
        if item["keys"] != item["survival"]:
            assert heart.replay(r)["heart_killed"] == int(item["survival"])


def test_imminent_death_is_detected_when_there_is_a_legal_escape(losses):
    r = losses[11144]
    i, reason = first_change(r)
    assert reason == "lethal"
    game = before(r, i)
    pick = r["actions"][i]
    policy = Survival(game, lambda *_: pick)
    assert policy.failure_if_played(pick) == "DEATH"
    obs = review.snapshot(game)
    better = policy(obs, policy.planner.combat)
    assert better != pick and obs["mask"][better]
    assert policy.failure_if_played(better) is None
    assert game.env.pool_live == 0
