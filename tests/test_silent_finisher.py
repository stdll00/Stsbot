import gzip
import json

import numpy as np
import pytest
from sts_env import replay_episodes

from scripts.silent_credit_eval import ROOT
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_finisher import MONSTER, SilentFinisher
from stsbot.a20.silent_lethal import POWER, TARGET
from stsbot.a20.tactics import CARDS, SOURCE


@pytest.fixture(scope="module")
def recorded():
    with gzip.open(ROOT / "fast-rest_draft-a0-681221-512.jsonl.gz", "rt") as source:
        rows = list(map(json.loads, source))
    policy = SilentFinisher(Runs(1, 0, character="silent", ascension=0).schema)

    def at(index, step):
        row = rows[index]
        actions = row["actions"]
        episode = replay_episodes(
            config_for("silent", ascension=0),
            [int(row["game_seed"])],
            actions,
            [0, len(actions)],
            [step],
            num_threads=1,
        )[0][0]
        obs = {k: v[0].copy() for k, v in episode.observation().items()}
        return policy, obs, actions[step], episode

    return at


def test_last_card_before_time_warp_prevents_damage(recorded):
    policy, obs, prior, episode = recorded(16, 878)
    _, _, _, reference = recorded(16, 878)
    move = policy.choose(obs, prior)
    assert obs["mask"][move]
    assert CARDS[obs["cards"][SOURCE[move], 0]] == "Defend_G"
    assert not reference.step(prior)
    assert not episode.step(move)
    hp = policy.s["hp"]
    assert episode.observation()["scalars"][0, hp] == reference.observation()["scalars"][0, hp] + 5


def test_skip_setup_only_when_no_more_cards_can_be_played(recorded):
    policy, obs, prior, _ = recorded(18, 783)
    assert CARDS[obs["cards"][SOURCE[prior], 0]] == "Blade Dance"
    move = policy.choose(obs, prior)
    assert CARDS[obs["cards"][SOURCE[move], 0]] == "Backflip"
    powers = obs["powers"]
    powers[powers[:, 1] == POWER.index("Time Warp"), 2] = 10
    assert policy.choose(obs, prior) == prior


def test_retarget_a_shiv_to_a_living_cultist(recorded):
    policy, obs, prior, _ = recorded(43, 1012)
    move = policy.choose(obs, prior)
    assert SOURCE[move] == SOURCE[prior] and obs["mask"][move]
    assert MONSTER[obs["monsters"][TARGET[move], 0]] == "Cultist"
    assert MONSTER[obs["monsters"][TARGET[prior], 0]] == "AwakenedOne"
    obs["mask"][move] = 0
    assert policy.choose(obs, prior) == prior


def test_preserve_direct_hit_with_poison_finish(recorded):
    policy, obs, prior, _ = recorded(16, 878)
    # Four poison and one block on Time Eater in this modified observation.
    obs["monsters"][0, 5] = 1
    obs["monsters"][0, 3] = obs["hand_dmg"][SOURCE[prior], 0] + 3
    assert policy.choose(obs, prior) == prior
    obs["monsters"][0, 3] += 1
    assert policy.choose(obs, prior) != prior


def test_defer_to_policy_on_other_floors_kills_and_hidden_information(recorded):
    for name, value in (
        ("floor", 33),
        ("runic_dome", 1),
        ("obs_overflow", 1),
        ("free_kill_plays_0", 1),
    ):
        policy, obs, prior, _ = recorded(16, 878)
        obs["scalars"][policy.s[name]] = value
        before = {k: v.copy() for k, v in obs.items()}
        assert policy.choose(obs, prior) == prior
        for key, table in before.items():
            np.testing.assert_array_equal(obs[key], table)
