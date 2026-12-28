import gzip
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.silent_battles import (
    CARDS,
    BattleStudent,
    additions,
    entrances,
    jobs,
    simulate,
    substitutions,
    training_runs,
)
from scripts.silent_credit_train import Simulator
from stsbot.a20.tactics import VERB


@pytest.fixture(scope="module")
def small():
    source = Path("experiments/silent-a0/fast-a0-a0-761992-512.jsonl.gz")
    with gzip.open(source) as handle:
        rows = list(map(json.loads, islice(handle, 20)))
    sim = Simulator(SimpleNamespace(seed=3, batch=8, device="cpu"))
    return sim, rows


def test_refuse_evaluation_inputs(small, tmp_path):
    _, rows = small
    with gzip.open(tmp_path / "a0-761992-20.jsonl.gz", "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="training seeds"):
        training_runs(tmp_path, 761992, 20, "a0")


@pytest.mark.parametrize("floor", [16, 33, 50, 54, 55])
@torch.inference_mode()
def test_combat_scores_match_frozen_student(small, floor):
    sim, rows = small
    starts = list(islice(entrances(sim.game.schema, rows, floor), 5))
    batch = []
    for ep, row, t, _ in starts:
        assert not ep.step(row["actions"][t])
        batch.append(ep.observation())
    assert batch
    obs = {k: np.concatenate([o[k] for o in batch]) for k in batch[0]}
    x = sim.encode(obs)
    expected = sim.actor(x)[0].cpu().numpy()
    actions, actual = BattleStudent(sim, floor).scores(obs)
    np.testing.assert_array_equal(actions, x.actions.numpy())
    np.testing.assert_allclose(actual[actions >= 0], expected[actions >= 0], atol=1e-4, rtol=1e-5)
    assert np.isneginf(actual[actions < 0]).all()


def test_map_copies_get_one_card_each_and_do_not_change_real_deck(small):
    sim, rows = small
    ep, row, t, _ = next(entrances(sim.game.schema, rows, 33))
    deck = ep.deck()
    record = {}
    jobs = list(additions(ep, row["actions"][t], record, 7919))
    assert record["world"] == 7919
    assert len(jobs) == len(CARDS) + 1
    assert jobs[0][0].deck() == deck
    for name, (copy, move, outcome) in zip(CARDS, jobs[1:], strict=True):
        assert len(copy.deck()) == len(deck) + 1
        assert copy.deck()[-1]["id"] == name
        assert copy.observation()["mask"][0, move]
        assert outcome is record["results"][name]
    assert ep.deck() == deck
    assert simulate(sim, 33, iter(jobs)) == len(jobs)
    assert all(x in ([0], [1]) for x in record["results"].values())


def test_clock_forks_one_time_eater_at_the_same_map_move(small):
    sim, _ = small
    args = SimpleNamespace(
        profile="a0",
        source=Path("experiments/silent-wave/offers"),
        seeds=[681284],
        games=1024,
        floor=50,
        task="clock",
    )
    records = []
    branches = list(islice(jobs(args, sim.game.schema, records), 3))
    assert len(records) == 1 and records[0]["name"] == "Time Eater"
    assert all(ep is branches[0][0] and a == branches[0][1] for ep, a, *_ in branches)
    arms = ("control", "last_play", "timing")
    assert tuple(branch[3][0] for branch in branches) == arms
    assert simulate(sim, 50, iter(branches), clock=True) == 3
    for arm in arms:
        assert records[0][arm] in ([0], [1])


def test_substitute_only_at_first_choice_per_turn(small):
    sim, rows = small
    schema = sim.game.schema
    ep, row, t, name = next(entrances(schema, rows, 50))
    cases = []
    stream = substitutions(schema, ep, row, t, {"floor": 50, "name": name}, cases)
    steps = {}
    for state, move, target in stream:
        case = cases[-1]
        obs = state.observation()
        assert case["prior"] == row["actions"][case["step"]]
        assert move != case["prior"] and obs["mask"][0, move]
        assert VERB[move] in ("PLAY", "USE_POTION", "END_TURN")
        assert target is case["outcomes"][case["moves"].index(move)]
        assert steps.setdefault(case["turn"], case["step"]) == case["step"]
    assert len(steps) == len(cases) > 0
