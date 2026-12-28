import gzip
import json
import runpy

import numpy as np
import pytest
from sts_env import replay_episodes, train_seed

from scripts.seed_pages import bundle_students
from scripts.silent_ascent_eval import make_tempo
from scripts.silent_summit_report import check_log
from scripts.silent_tempo_credit import Replay, assign, summarize
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_tempo import CLOCK, END, TimeEaterSearch, _select
from stsbot.a20.tactics import CARDS, SOURCE


def test_paired_values_require_two_improvements_a_margin_and_no_survival_loss():
    moves = np.array([9, 16])
    prior = 16
    live = np.ones((2, 3), bool)

    def select(values, survival=live):
        return _select(moves, prior, np.array([values, [0, 0, 0]]), survival)

    assert select([4, 4, 4]) == prior
    assert select([100, -1, 0]) == prior
    assert select([12, 6, -1]) == 9
    assert select([12, 6, -1], np.array([[1, 1, 0], [1, 1, 1]])) == prior


@pytest.fixture(scope="module")
def clock():
    # Training run 0 at floor 50. Replay the browser's first ten decisions
    # in this fight after the map selection in the no-search training run.
    with gzip.open("experiments/silent-wave/offers/wave4-681289-1024.jsonl.gz", "rt") as f:
        row = json.loads(next(f))
    seed = int(row["game_seed"])
    assert seed == train_seed(681289, 0, 0)
    prefix = row["actions"][:870] + [43, 9, 16, 37, 8, 8, 0, 8, 9, 16]
    game = Runs(1, 0, character="silent", ascension=0)
    saved, _ = replay_episodes(
        config_for("silent", ascension=0),
        [seed],
        prefix,
        [0, len(prefix)],
        [len(prefix) - 1],
        num_threads=1,
    )
    game.env.load_episode(0, saved[0])
    assert not game.step([prefix[-1]])["terminated"][0]
    return game


def test_search_reproduces_the_public_choice_without_advancing_the_game(clock, tmp_path):
    bundle_students(tmp_path)
    load = runpy.run_path(str(tmp_path / "policy.py"))["load_policy"]
    policy = make_tempo(clock, load, tmp_path)
    obs = {k: v[0].copy() for k, v in clock.observe().items()}
    assert policy.eligible(obs, 16)
    assert CARDS[obs["cards"][SOURCE[16], 0]] == "Shiv"
    for _ in range(2):
        chosen = policy.choose(obs, 16)
        assert chosen == 9 and obs["mask"][chosen]
        assert CARDS[obs["cards"][SOURCE[chosen], 0]] == "Leg Sweep"
        assert not clock.env.pool_live
        for key, before in obs.items():
            np.testing.assert_array_equal(clock.observe()[key][0], before)


def test_search_runs_only_before_time_warp_and_preserves_certified_kills(clock):
    policy = TimeEaterSearch(clock, lambda _: pytest.fail("unexpected branch"))
    obs = {k: v[0].copy() for k, v in clock.observe().items()}
    assert policy.choose(obs, END) == END
    for field in ("ascension", "obs_overflow", "runic_dome", "free_kill_plays_0"):
        st = obs["scalars"].copy()
        st[policy.s[field]] = 1
        assert policy.choose(dict(obs, scalars=st), 16) == 16
    powers = obs["powers"]
    effect = (powers[:, 0] == 1) & (powers[:, 1] == CLOCK)
    assert effect.sum() == 1
    for count in (8, 9, 10, 11):
        powers[effect, 2] = count
        assert bool(policy.eligible(obs, 16)) == (count in (9, 10))
    obs["monsters"][0, 0] = 0
    powers[effect, 2] = 9
    assert policy.choose(obs, 16) == 16


def test_failed_forecast_releases_the_pool(clock):
    def stop(_):
        raise RuntimeError("test failure")

    policy = TimeEaterSearch(clock, stop)
    with pytest.raises(RuntimeError, match="test failure"):
        policy.choose({k: v[0] for k, v in clock.observe().items()}, 16)
    assert not clock.env.pool_live


def test_tempo_is_the_only_logged_intervention_for_the_decision():
    entry = [[0, 0, 1]]
    row = {"index": 0, "actions": [1], "interventions": {"tempo": entry}}
    check_log(row, np.ones((1, 2)))
    row["interventions"]["moves"] = entry
    with pytest.raises(ValueError, match="Bad tempo"):
        check_log(row, np.ones((1, 2)))


def test_one_fight_can_have_opposing_action_effects():
    # The first override saves the fight. The second one loses it again.
    # Its final outcome alone would miss both effects.
    rows = [
        {"index": 1, "original_win": 0, "clock": 9, "new": "END_TURN"},
        {"index": 1, "original_win": 1, "clock": 10, "new": "Leg Sweep"},
    ]
    assign(rows, 0, 0)
    assert [r["credit"] for r in rows] == [1, -1]
    assert sum(r["credit"] for r in rows) == 0
    result = summarize(rows)
    assert result["fights"] == 1 and result["decisions"] == 2
    assert result["by_clock"]["10"]["losses"] == 1
    assert result["by_action"]["END_TURN"]["gains"] == 1
    with pytest.raises(ValueError, match="Control fight"):
        assign(rows, 1, 0)


def test_unrelated_actions_cannot_earn_credit():
    runner = object.__new__(Replay)
    row = {
        "game_seed": "31",
        "act": 3,
        "outcome": "DEATH",
        "interventions": {"tempo": []},
        "actions": [1, 2, 3],
    }
    assert runner.audit(row, row) == []
    with pytest.raises(ValueError, match="Unexplained difference"):
        runner.audit(row, dict(row, actions=[1, 3, 2]))
    with pytest.raises(ValueError, match="first change"):
        runner.audit(row, dict(row, interventions={"tempo": [[2, 3, 4]]}, actions=[1, 1, 4]))
    with pytest.raises(ValueError, match="Unpaired"):
        runner.audit(row, dict(row, game_seed="32"))
