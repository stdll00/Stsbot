import gzip
import json

import numpy as np
import pytest
from sts_env import replay_episodes

from scripts.silent_credit_eval import ROOT
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_craft import SilentCraft
from stsbot.a20.tactics import CARDS, SOURCE, VERB


@pytest.fixture(scope="module")
def archived():
    with gzip.open(ROOT / "fast-rest_draft-a0-681221-512.jsonl.gz", "rt") as file:
        rows = list(map(json.loads, file))
    schema = Runs(1, 0, character="silent", ascension=0).schema
    choose = SilentCraft(schema)

    def restore(i, t):
        row = rows[i]
        acts = row["actions"]
        ep = replay_episodes(
            config_for("silent", ascension=0),
            [int(row["game_seed"])],
            acts,
            [0, len(acts)],
            [t],
            num_threads=1,
        )[0][0]
        return {k: v[0].copy() for k, v in ep.observation().items()}, acts[t]

    return schema, choose, restore


@pytest.mark.parametrize(
    "i,t,expected",
    [
        (2, 433, "Footwork"),
        (6, 257, "Strike_G"),
        (16, 129, "Strike_G"),
        (6, 291, "Apotheosis"),
        (14, 311, "Catalyst"),
    ],
)
def test_permanent_choices_use_legal_cards(archived, i, t, expected):
    _, rule, restore = archived
    obs, prior = restore(i, t)
    move = rule.choose(obs, prior)
    assert move != prior and obs["mask"][move] and VERB[move] == "SELECT_CARD"
    assert CARDS[obs["cards"][SOURCE[move], 0]] == expected
    obs["mask"][move] = 0
    assert rule.choose(obs, prior) != move


def test_skip_duplicate_curse_and_preserve_valuable_duplicate(archived):
    _, rule, restore = archived
    obs, prior = restore(34, 599)
    assert rule.purpose[obs["scalars"][rule.s["select_purpose"]]] == "DUPLICATE"
    assert rule.choose(obs, prior) == prior
    obs["cards"][SOURCE[prior], 0] = CARDS.index("Doubt")
    move = rule.choose(obs, prior)
    assert move != prior and obs["mask"][move]
    assert CARDS[obs["cards"][SOURCE[move], 0]] != "Doubt"
    obs["scalars"][rule.s["obs_overflow"]] = 1
    assert rule.choose(obs, prior) == prior


def test_shop_purge_only_if_legal_and_before_final_boss(archived):
    _, rule, restore = archived
    obs, prior = restore(4, 395)
    selected = rule.choose(obs, prior)
    assert obs["mask"][selected]
    assert obs["options"][SOURCE[selected], 0] == rule.purge
    obs["scalars"][rule.s["floor"]] = 50
    assert rule.choose(obs, prior) == prior
    obs["scalars"][rule.s["floor"]] = 28
    obs["mask"][selected] = 0
    assert rule.choose(obs, prior) in np.flatnonzero(obs["mask"])
