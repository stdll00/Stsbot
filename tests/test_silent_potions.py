import gzip
import json

import numpy as np
import pytest
from sts_env import replay_episodes

from scripts.silent_credit_eval import ROOT
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_potions import POTIONS, SilentPotions
from stsbot.a20.tactics import CARDS, SOURCE, VERB


@pytest.fixture(scope="module")
def recorded():
    with gzip.open(ROOT / "live-a0-681205-256.jsonl.gz", "rt") as source:
        rows = list(map(json.loads, source))
    schema = Runs(1, 0, character="silent", ascension=0).schema

    def position(index, t):
        row = rows[index]
        actions = row["actions"]
        episode = replay_episodes(
            config_for("silent", ascension=0),
            [int(row["game_seed"])],
            actions,
            [0, len(actions)],
            [t],
            num_threads=1,
        )[0][0]
        obs = {k: v[0].copy() for k, v in episode.observation().items()}
        return SilentPotions(schema), obs, actions[t], episode

    return position


def test_save_two_dexterity_potions_when_the_hand_is_spent(recorded):
    policy, obs, prior, episode = recorded(27, 639)
    assert POTIONS[obs["potions"][SOURCE[prior], policy.potion]] == "Dexterity Potion"
    assert VERB[np.flatnonzero(obs["mask"])].tolist().count("PLAY") == 0
    move = policy.choose(obs, prior)
    assert obs["mask"][move] and VERB[move] == "END_TURN"
    assert not episode.step(move)
    np.testing.assert_array_equal(
        episode.observation()["potions"][0, :, policy.potion], obs["potions"][:, policy.potion]
    )


def test_free_neutralize_before_scaling_potion(recorded):
    policy, obs, prior, _ = recorded(7, 394)
    action = policy.choose(obs, prior)
    assert obs["mask"][action] and VERB[action] == "PLAY"
    assert CARDS[obs["cards"][SOURCE[action], 0]] == "Neutralize"
    assert policy.choose(obs, action) == action
    obs["potions"][SOURCE[prior], policy.potion] = POTIONS.index("Block Potion")
    assert policy.choose(obs, prior) == prior


def test_leave_boss_and_high_risk_decisions_to_model(recorded):
    for index, step in ((27, 162), (28, 588)):
        policy, obs, prior, _ = recorded(index, step)
        assert policy.choose(obs, prior) == prior
    for field, value in (("runic_dome", 1), ("hp", 1), ("incoming_max", 30), ("potion_slots", 1)):
        policy, obs, prior, _ = recorded(7, 394)
        obs["scalars"][policy.s[field]] = value
        assert policy.choose(obs, prior) == prior
