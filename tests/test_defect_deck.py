import gzip
import json

import numpy as np
import pytest

from scripts.defect_credit import fit
from scripts.defect_rare import forks
from scripts.report_defect_deck import compare
from stsbot.a20.defect_act1 import DefectAct1
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, RELICS, SOURCE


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


def test_heart_relics_preserve_potions_skips_and_incomplete_decks():
    policy, obs, st, s = setup_offer([], ["Strike_B"] * 3 + ["Defend_B"] * 2)
    st[s["act"]] = 1
    st[s["decision_kind"]] = policy.builder.boss_relic
    obs["mask"][0, [207, 208, 71]] = 1
    obs["options"][0, :2, 1] = [RELICS.index("Fusion Hammer"), RELICS.index("Pandora's Box")]

    def choose(prior=207):
        chosen = np.array([prior])
        policy.apply(obs, np.array([True]), np.array([False]), chosen)
        return chosen[0]

    policy.builder.heart_relics = True
    assert choose() == 208
    assert choose(240) == 240
    assert choose(71) == 71
    obs["mask"][0, 208] = 0
    assert choose() == 207
    obs["mask"][0, 208] = 1
    st[s["ascension"]] = 0
    assert choose() == 207
    st[s["ascension"]] = 20
    obs["cards"][0, -1] = 0
    assert choose() == 207
    st[s["deck_size"]] = 4
    assert choose() == 207


def test_city_relics_respect_energy_and_focus():
    policy, obs, st, s = setup_offer([], ["Defragment"])
    st[s["decision_kind"]] = policy.builder.boss_relic
    obs["mask"][0, 207:210] = 1
    obs["options"][0, :3, 1] = [RELICS.index(n) for n in ("Snecko Eye", "Inserter", "Cursed Key")]
    st[s["energy_master"]] = 3
    assert policy.builder.relic(obs, 0, 207) == 208
    obs["cards"][0, -1, 0] = CARDS.index("Cold Snap")
    assert policy.builder.relic(obs, 0, 207) == 207
    obs["relics"][0, 0, 0] = RELICS.index("Runic Pyramid")
    assert policy.builder.relic(obs, 0, 207) == 209
    st[s["energy_master"]] = 4
    assert policy.builder.relic(obs, 0, 207) == 207
    policy.builder.heart_relics = True
    policy.use_pre_heart_policy()
    assert not policy.builder.heart_relics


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
    changed = {(20, 111): ([1, 3], {"Act 2": True})}
    with pytest.raises(ValueError, match="approach"):
        compare(before, changed)
    assert compare(before, changed, routes=True)["Act 1", "changed"] == 1
    with pytest.raises(ValueError, match="seeds"):
        compare(before, {(20, 112): ([1, 3], {"Act 2": True})}, routes=True)
    with pytest.raises(ValueError, match="seeds"):
        compare(before, {(0, 111): ([1, 2], {"Act 2": True})})


@pytest.mark.parametrize(
    "card, owned, floor, expected",
    [
        ("Seek", (), 46, 122),
        ("Self Repair", (), 43, 122),
        ("Self Repair", (), 44, 121),
        ("Loop", ("Glacier",), 42, 121),
        ("Loop", ("Glacier", "Cold Snap"), 42, 122),
        ("Coolheaded", ("Chill", "Glacier"), 42, 121),
        ("Coolheaded", ("Chill", "Glacier", "Defragment"), 42, 122),
        ("Storm", ("Buffer", "Loop", "Echo Form", "Chill", "Self Repair"), 42, 121),
        ("Storm", ("Buffer", "Loop", "Echo Form", "Defragment", "Self Repair"), 42, 122),
    ],
)
def test_beyond_support_uses_the_visible_deck_and_remaining_floors(card, owned, floor, expected):
    policy, obs, state, s = setup_offer(["Rebound", card], owned)
    state[s["floor"]] = floor
    state[s["act"]] = 3
    assert policy.builder.choose(obs, 0, 121) == 121  # A20
    state[s["ascension"]] = 0
    assert policy.builder.choose(obs, 0, 121) == expected
    policy.use_deck_policy()
    assert policy.builder.choose(obs, 0, 121) == 121


def test_support_keeps_scaling_cards_and_respects_incomplete_or_forced_choices():
    policy, obs, state, s = setup_offer(["Echo Form", "Seek"], ("Echo Form",))
    state[s["act"]] = 3
    state[s["ascension"]] = 0
    assert policy.builder.choose(obs, 0, 121) == 121
    assert policy.builder.choose(obs, 0, 240) == 122
    state[s["deck_size"]] += 1
    assert policy.builder.choose(obs, 0, 240) == 240
    state[s["deck_size"]] -= 1
    obs["mask"][0, 240] = 0
    obs["cards"][0, SOURCE[121], 0] = CARDS.index("Rebound")
    assert policy.builder.choose(obs, 0, 121) == 121


def test_beyond_upgrade_extends_smithing_but_leaves_removals_to_builder():
    policy, obs, state, s = setup_offer(["Zap", "Defragment", "Strike_B"])
    state[s["act"]] = 3
    state[s["decision_kind"]] = policy.builder.select
    obs["mask"][0, 240] = 0

    def choose(purpose):
        state[s["select_purpose"]] = policy.games.schema.code("select_purpose", purpose)
        actions = np.array([121])
        policy.apply(obs, np.array([True]), np.array([False]), actions)
        return actions[0]

    assert choose("UPGRADE") == 122
    assert choose("REMOVE") == 123
    policy.use_deck_policy()
    assert choose("UPGRADE") == 121
