import gzip
import json
from itertools import islice

import numpy as np
import pytest
from sts_env import replay_episodes

from scripts.silent_summit_report import check_log
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_rescue import SilentRescue


@pytest.fixture
def threat():
    # Floor 6 of a training run. Stop at the first decision we might change.
    with gzip.open("experiments/silent-wave/offers/wave2-681287-1024.jsonl.gz", "rt") as stream:
        row = json.loads(next(islice(stream, 4, 5)))
    game = Runs(1, 0, character="silent", ascension=0)
    actions = row["actions"][:80]
    ep = replay_episodes(
        config_for("silent", ascension=0),
        [int(row["game_seed"])],
        actions,
        [0, len(actions)],
        [len(actions) - 1],
        num_threads=1,
    )[0][0]
    game.env.load_episode(0, ep)
    assert not game.step([actions[-1]])["terminated"][0]
    obs = {k: v[0].copy() for k, v in game.observe().items()}
    rescue = SilentRescue(game, lambda view: int(view["mask"].argmax()))
    return game, rescue, obs, row["actions"][80]


def test_forecast_and_search_leave_the_live_game_unchanged(threat):
    game, rescue, obs, prior = threat
    assert rescue.eligible(obs)
    choice = rescue.choose(obs, prior)
    assert obs["mask"][choice]
    assert rescue.choose(obs, prior) == choice
    for name, before in obs.items():
        np.testing.assert_array_equal(game.observe()[name][0], before)


def test_only_a_fatal_forecast_can_trigger_search(threat, monkeypatch):
    _, rescue, obs, prior = threat
    other = int(next(a for a in np.flatnonzero(obs["mask"]) if a != prior))
    monkeypatch.setattr(rescue, "_fatal", lambda move, turn: False)
    monkeypatch.setattr(rescue, "plan", lambda active: np.array([other]))
    assert rescue.choose(obs, prior) == prior
    monkeypatch.setattr(rescue, "_fatal", lambda move, turn: True)
    assert rescue.choose(obs, prior) == other
    monkeypatch.setattr(rescue, "plan", lambda active: np.array([-1]))
    assert rescue.choose(obs, prior) == prior


@pytest.mark.parametrize("field", ["ascension", "obs_overflow", "runic_dome", "block"])
def test_no_simulation_when_ineligible(threat, monkeypatch, field):
    _, rescue, obs, prior = threat
    obs["scalars"][rescue.s[field]] = 200 if field == "block" else 1
    monkeypatch.setattr(rescue, "_fatal", lambda *args: pytest.fail("unexpected simulation"))
    assert rescue.choose(obs, prior) == prior


def test_rescue_and_other_logged_changes_cannot_share_a_step():
    row = {"index": 0, "actions": [1], "interventions": {"rescue": [[0, 0, 1]]}}
    mask = np.ones((1, 2))
    check_log(row, mask)
    row["interventions"]["moves"] = [[0, 0, 1]]
    with pytest.raises(ValueError, match="Bad rescue"):
        check_log(row, mask)
