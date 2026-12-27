import gzip
import json
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.model_versions import SILENT_VALUE
from scripts.silent_credit_eval import ROOT
from scripts.silent_credit_train import Simulator
from scripts.silent_summit import branch, starts
from scripts.silent_summit_report import verify_runs
from stsbot.a20.environment import Runs
from stsbot.a20.silent_rollout import SilentRollout, time_eater


@pytest.fixture(scope="module")
def archived():
    with gzip.open(ROOT / "fast-rest_draft-a0-681221-512.jsonl.gz", "rt") as data:
        rows = {
            i: json.loads(line) for i, line in enumerate(islice(data, 44)) if i in (11, 18, 30, 43)
        }
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield rows
    finally:
        torch.set_num_threads(threads)


def test_control_preserves_prefix_and_replays_the_local_policy(archived):
    rows = [archived[11], archived[43]]
    control = branch(rows, "rest_draft", 50, "none", 2, 1, "cpu")
    assert [r["fork"] for r in control] == [917, 995]
    # Different devices can break a tie between legal plays differently.
    # Replaying these newly inferred moves must reproduce every terminal field.
    verify_runs(control, rows, 50)
    for source, replay in zip(rows, control, strict=True):
        assert replay["index"] == source["index"]
        assert replay["changes"] == source["changes"]
        assert replay["interventions"] == {**source["interventions"], "combat": []}


def test_restored_episodes_reproduce_archived_endings_with_recorded_moves(archived):
    rows = [archived[11], archived[43]]
    game = Runs(2, 0, character="silent", ascension=0)
    stops = starts(game, rows, 50)
    lengths = [r["decisions"] - t for r, t in zip(rows, stops, strict=True)]
    for step in range(max(lengths)):
        moves = game.observe()["mask"].argmax(1)
        for i, length in enumerate(lengths):
            if step < length:
                moves[i] = rows[i]["actions"][stops[i] + step]
        ended = game.step(moves)["terminated"]
        for i, length in enumerate(lengths):
            if step < length:
                assert bool(ended[i]) == (step + 1 == length)
                if ended[i]:
                    assert all(rows[i][k] == v for k, v in game.result(i).items())


def test_reject_incomplete_control_or_absent_floor(archived):
    game = Runs(1, 0, character="silent", ascension=0)
    row = archived[11]
    with pytest.raises(ValueError, match="Bad control run"):
        starts(game, [dict(row, actions=row["actions"][:-1])], 50)
    with pytest.raises(ValueError, match="Missing boss"):
        starts(game, [row], 55)


def test_time_eater_filter_keeps_all_other_actions(archived):
    rows = [archived[18], archived[43]]
    game = Runs(2, 0, character="silent", ascension=0)
    stops = starts(game, rows, 50)
    assert time_eater(game.schema, game.observe()).tolist() == [True, False]
    untouched = branch(rows[1:], "rest_draft", 50, "rollout", 2, 2, "cpu", time_only=True)
    assert untouched == [{**rows[1], "fork": stops[1]}]


def test_search_is_legal_and_preserves_the_real_episode(archived):
    rows = [archived[11], archived[18], archived[30]]
    sim = Simulator(SimpleNamespace(batch=len(rows), seed=2026, device="cpu"))
    game = sim.game
    stops = starts(game, rows, 50)
    prior = np.array([row["actions"][t] for row, t in zip(rows, stops, strict=True)])
    before = {key: value.copy() for key, value in game.observe().items()}
    search = SilentRollout(sim, 50, SILENT_VALUE, trials=2, turns=1)
    # The second run is inactive. The third enters the floor at a noncombat decision.
    active = np.array([True, False, True])
    assert before["scalars"][2, search.s["decision_kind"]] != search.combat
    choices = search.choose(active, prior.copy())
    assert before["mask"][np.arange(len(rows)), choices].all()
    assert choices[0] != prior[0]
    np.testing.assert_array_equal(choices[1:], prior[1:])
    assert game.env.pool_len == 0
    for key, value in game.observe().items():
        np.testing.assert_array_equal(value, before[key])

    # Continuing with the original actions must reproduce even subsequent draws.
    suffixes = [r["actions"][t:] for r, t in zip(rows, stops, strict=True)]
    for i, moves in enumerate(zip(*suffixes), 1):
        result = game.step(moves)
        assert result["terminated"].tolist() == [i == len(suffix) for suffix in suffixes]
    assert game.result(0)["decisions"] == rows[0]["decisions"]
