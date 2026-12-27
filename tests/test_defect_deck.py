import gzip
import json

import numpy as np
import pytest

from scripts.defect_credit import fit
from scripts.defect_rare import forks
from scripts.report_defect_deck import compare
from stsbot.a20.defect_act1 import DefectAct1
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, SOURCE


def setup_offer(names, owned=()):
    game = Runs(1, 0, character="defect")
    policy = DefectAct1(game)
    obs = game.observe()
    state = obs["scalars"][0]
    s = policy.boss.s
    state[s["act"]] = 2
    state[s["decision_kind"]] = policy.builder.reward
    state[s["deck_size"]] = len(owned)
    obs["mask"][0] = 0
    obs["mask"][0, 240] = 1
    obs["cards"][0] = 0
    for a, name in enumerate(names, 121):
        obs["mask"][0, a] = 1
        obs["cards"][0, SOURCE[a], 0] = CARDS.index(name)
    for i, name in enumerate(owned):
        obs["cards"][0, -1 - i, :4] = [CARDS.index(name), policy.builder.deck, 0, 1]
    return policy, obs, state, s


def test_boss_reward_only_changes_post_boss_and_preserves_non_card_actions():
    policy, obs, state, s = setup_offer(["Reboot", "Biased Cognition"])
    state[s["act"]] = 1
    state[s["floor"]] = 16

    def choose(a):
        actions = np.array([a])
        policy.apply(obs, np.array([True]), np.array([False]), actions)
        return actions[0]

    assert choose(121) == 122
    obs["mask"][0, 71] = 1
    assert choose(71) == 71
    state[s["floor"]] = 17
    assert choose(121) == 121
    state[s["floor"]] = 16
    policy.use_merged_policy()
    assert choose(121) == 121


def test_focus_changes_capacity_choice_and_incomplete_decks_fall_back():
    for owned, expected in [
        (("Strike_B",), 121),
        (("Defragment",), 122),
        (("Cold Snap", "Glacier"), 122),
        (("Defragment", "Capacitor"), 121),
    ]:
        policy, obs, state, s = setup_offer(["Rebound", "Capacitor"], owned)
        assert policy.builder.choose(obs, 0, 121) == expected
        obs["mask"][0, 240] = 0
        assert policy.builder.choose(obs, 0, 121) == 121
        state[s["decision_kind"]] = policy.builder.shop
        assert policy.builder.choose(obs, 0, 121) == expected
        state[s["deck_size"]] += 1
        assert policy.builder.choose(obs, 0, 121) == 121


def test_removal_protects_powers_without_hijacking_upgrades_or_confirmation():
    policy, obs, state, s = setup_offer(["Echo Form", "Strike_B", "Decay"])
    state[s["decision_kind"]] = policy.builder.select
    for purpose in ("TRANSFORM", "REMOVE", "UPGRADE"):
        state[s["select_purpose"]] = policy.games.schema.code("select_purpose", purpose)
        assert policy.builder.choose(obs, 0, 121) == (121 if purpose == "UPGRADE" else 123)
    state[s["select_purpose"]] = policy.games.schema.code("select_purpose", "REMOVE")
    obs["mask"][0, 123] = 0
    assert policy.builder.choose(obs, 0, 121) == 122
    obs["mask"][0, 239] = 1
    assert policy.builder.choose(obs, 0, 239) == 239
    actions = np.array([121])
    policy.builder.apply(obs, np.array([False]), actions)
    assert actions[0] == 121


def test_rare_training_prefix_and_all_skip_pairs_reproduce():
    with gzip.open("experiments/defect-act1/relics/relics2.jsonl.gz", "rt") as f:
        row = json.loads(next(f))
    with gzip.open("experiments/defect-deck/rare.jsonl.gz", "rt") as f:
        records = list(map(json.loads, f))
    group = forks([row])[0]
    assert group["actions"] == records[0]["actions"]
    assert [b["card"] for b in group["branches"]] == [b["card"] for b in records[0]["branches"]]
    with open("models/a20/defect/act1-rare.json", encoding="utf8") as f:
        assert fit(records) == json.load(f)


def test_deck_comparison_rejects_different_prefix_or_cohort():
    before = {(20, 111): ([1, 2], {"Act 2": False})}
    assert compare(before, {(20, 111): ([1, 2], {"Act 2": True})})[("Act 2", "gained")] == 1
    paired = compare(
        {1: ([1], {"City boss": True, "Act 2": False})},
        {1: ([1], {"City boss": True, "Act 2": True})},
    )
    assert paired["City boss", "both entered"] == paired["City boss", "after wins"] == 1
    assert paired["City boss", "before wins"] == 0
    with pytest.raises(ValueError, match="approach"):
        compare(before, {(20, 111): ([1, 3], {"Act 2": True})})
    with pytest.raises(ValueError, match="seeds"):
        compare(before, {(0, 111): ([1, 2], {"Act 2": True})})
