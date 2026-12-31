import gzip
import json
from copy import deepcopy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.silent_battles import BattleStudent, entrances
from scripts.silent_credit_train import Simulator
from scripts.silent_offers import (
    RestView,
    ShopView,
    attribution,
    compare,
    describe,
    first_event_choices,
    fit,
    read_matched,
)
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_potions import POTIONS
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB


def test_first_event_skips_forced_steps_and_does_not_count_the_same_room_twice():
    valid = np.array([False, True, True, True, True, True, True])
    floor = np.array([2, 2, 2, 2, 5, 6, 7])
    mask = np.zeros((len(valid), len(VERB)), dtype=bool)
    a, b = np.flatnonzero(VERB == "CHOOSE_OPTION")[:2]
    mask[:, a] = True
    mask[[0, 2, 3, 4, 6], b] = True
    mask[1, np.flatnonzero(VERB == "SKIP")[0]] = True
    assert np.flatnonzero(first_event_choices(floor, valid, mask)).tolist() == [2, 4, 6]
    assert not first_event_choices(floor, ~mask[:, a], mask).any()


def record(parent=0):
    row = {
        "parent": parent,
        "act": 2,
        "floor": 33,
        "prior": 33,
        "choices": [33, 34, 35],
        "names": ["", "good", "neutral"],
        "worlds": [
            {
                "seed": "998",
                "results": [[45, 3, "DEATH", 0], [55, 4, "VICTORY", 1], [54, 4, "DEATH", 0]],
            }
        ],
    }
    return row


def test_fit_uses_the_other_actions_from_the_same_offer():
    r = record()
    v = fit([r], "rare", shrink=0)
    assert v["33"] == pytest.approx({"": -1.35, "good": 1.2, "neutral": 0.15})
    assert v["33"] == v["0"]
    assert fit([r], "rare")["0"]["good"] < v["0"]["good"]
    assert "2" in fit([r], "reward")


def test_cross_validation_keeps_entire_parent_out_of_training():
    # All the observations come from a single parent. There is no evidence
    # left after holding it out, even if the same reward occurs many times.
    assert not compare([record() for _ in range(30)], "rare")
    results = compare([record(i) for i in range(20)], "rare")
    assert results["clear_gain"] == results["kill_gain"] == results["changes"] == 20
    assert results["kill_loss"] == 0


def test_action_credit_includes_skip_and_counts_both_directions():
    first, second = record(), record(1)
    second["prior"] = 34
    data = attribution([first, second], "rare")["33"]
    assert data["skip"]["samples"] == 2 and data["skip"]["chosen_by_parent"] == 1
    assert data["skip"]["clear_loss"] == data["good"]["clear_gain"] == 1
    assert data["neutral"]["clear_gain"] == data["neutral"]["kill_loss"] == 1


def test_reward_credit_against_skip_is_independent_of_the_original_choice():
    row = record()
    row["prior"] = 34
    ordinary = attribution([row], "reward")["2"]
    vs_skip = attribution([row], "reward", against_skip=True)["2"]
    assert ordinary["neutral"]["kill_loss"] == 1
    assert "skip" not in vs_skip
    assert vs_skip["good"]["chosen_by_parent"] == 1
    assert vs_skip["good"]["clear_gain"] == vs_skip["good"]["kill_gain"] == 1
    assert vs_skip["neutral"]["clear_gain"] == 1
    assert vs_skip["neutral"]["kill_loss"] == 0


def test_neow_labels_include_public_drawbacks_and_exclude_the_greeting():
    game = Runs(1, 0, character="silent", ascension=0)
    view = RewardView(game.schema)
    obs = game.observe()
    assert describe("neow", view, obs) is None
    game.step(obs["mask"].argmax(1))
    obs = game.observe()
    offer = describe("neow", view, obs)
    assert len(offer["names"]) == 4
    assert offer["names"][-1] == "BOSS_RELIC/NONE"
    assert offer["names"][2].split("/")[1] not in ("", "NONE")
    obs["mask"][0, offer["choices"][2]] = 0
    remaining = describe("neow", view, obs)
    assert remaining["names"] == offer["names"][:2] + offer["names"][3:]
    assert SOURCE[remaining["choices"][-1]] == 3


def test_camp_alternatives_keep_the_final_key_and_separate_upgrade_targets():
    game = Runs(1, 0, character="silent", ascension=0)
    view = RestView(game.schema)
    obs = game.observe()
    state, mask = obs["scalars"][0], obs["mask"][0]
    state[view.s["decision_kind"]] = view.guard.choices["CAMPFIRE"]
    state[view.s["floor"]] = 42
    state[view.s["act"]] = 3
    state[view.s["ruby_key"]] = 0
    actions = np.flatnonzero(VERB == "CHOOSE_OPTION")[:3].tolist()
    names = ["RestOption", "SmithOption", "RecallOption"]
    mask.fill(0)
    mask[actions] = 1
    for m, name in zip(actions, names, strict=True):
        obs["options"][0, SOURCE[m], :2] = view.option, view.camp.index(name)
    camp = describe("camp", view, obs)
    assert camp["names"] == names and camp["choices"] == actions
    assert camp["ruby_key"] == 0
    state[view.s["floor"]] = 49
    assert describe("camp", view, obs) is None
    state[view.s["ruby_key"]] = 1
    mask[actions[2]] = 0
    assert describe("camp", view, obs)["names"] == names[:2]

    state[view.s["decision_kind"]] = view.select
    cards = np.flatnonzero(VERB == "SELECT_CARD")[:3].tolist()
    mask.fill(0)
    mask[cards[:2]] = 1
    for m, name in zip(cards, ("Footwork", "Backflip", "Survivor"), strict=True):
        obs["cards"][0, SOURCE[m], 0] = CARDS.index(name)
    state[view.s["select_purpose"]] = game.schema.code("select_purpose", "REMOVE")
    assert describe("upgrade", view, obs) is None
    state[view.s["select_purpose"]] = view.upgrade
    upgrade = describe("upgrade", view, obs)
    assert upgrade["names"] == ["Footwork", "Backflip"] and upgrade["choices"] == cards[:2]
    state[view.s["obs_overflow"]] = 1
    assert describe("upgrade", view, obs) is None


def test_shop_compares_only_legal_purchases_with_leaving_at_current_prices():
    game = Runs(1, 0, character="silent", ascension=0)
    view = ShopView(game.schema)
    obs = game.observe()
    mask = obs["mask"][0]
    mask.fill(0)
    card = int(np.flatnonzero(VERB == "SELECT_CARD")[0])
    skip = int(np.flatnonzero(VERB == "SKIP")[0])
    options = np.flatnonzero(VERB == "CHOOSE_OPTION")[:4].tolist()
    obs["scalars"][0, view.s["gold"]] = 231
    c = obs["cards"][0, SOURCE[card]]
    c[0], c[view.deck.up], c[view.price] = CARDS.index("Backflip"), 1, 39
    items = [
        ("SHOP_RELIC", RELICS.index("Kunai"), 170),
        ("SHOP_POTION", POTIONS.index("FairyPotion"), 81),
        ("SHOP_PURGE", 0, 100),
        ("SHOP", 0, 75),
    ]
    for move, (kind, item, price) in zip(options, items, strict=True):
        obs["options"][0, SOURCE[move], :3] = view.kinds.index(kind), item, price
    mask[[card, *options]] = 1
    assert describe("shop", view, obs) is None
    mask[skip] = 1
    mask[VERB == "DISCARD_POTION"] = 1
    row = describe("shop", view, obs)
    assert row["choices"] == [card, *options[:3], skip]
    assert row["names"] == ["card/Backflip", "relic/Kunai", "potion/FairyPotion", "purge", ""]
    assert row["gold"] == 231
    assert row["prices"] == [39, 170, 81, 100, 0]
    assert row["up"] == [1, 0, 0, 0, 0]
    mask[options[0]] = 0
    assert describe("shop", view, obs)["prices"] == [39, 81, 100, 0]


def test_checked_labels_reject_bad_prefix_and_changed_rng(tmp_path):
    path = tmp_path / "rows.jsonl.gz"
    row = record()
    parent = dict(row, worlds=[])

    def load(r):
        with gzip.open(path, "wt") as f:
            print(json.dumps(r), file=f)
        return list(read_matched([(None, parent, [998])], path))

    assert load(row) == [row]
    with pytest.raises(ValueError, match="observation"):
        load(dict(row, prior=34))
    other = deepcopy(row)
    other["worlds"][0]["seed"] = "999"
    with pytest.raises(ValueError, match="seed"):
        load(other)
    other = deepcopy(row)
    other["worlds"][0]["results"].pop()
    with pytest.raises(ValueError, match="alternatives"):
        load(other)
    for result in (
        [49, 3, "NOT_TERMINAL", 0],
        [55, 4, "DEATH", 1],
        [45, 3, "VICTORY", 1],
        [56, 4, "VICTORY", 0],
        [31, 2, "DEATH", 0],
        [55.0, 4, "DEATH", 0],
    ):
        other = deepcopy(row)
        other["worlds"][0]["results"][1] = result
        with pytest.raises(ValueError, match="continuation"):
            load(other)


@pytest.mark.parametrize(
    ("kind", "seed"),
    [
        ("event", 681284),
        ("relic", 681284),
        ("rare", 681284),
        ("reward", 681286),
        ("neow", 681287),
        ("upgrade", 681289),
    ],
)
def test_archived_offer_tables_are_derived_from_matched_outcomes(kind, seed):
    root = Path("experiments/silent-wave/offers")
    prefix = f"fork-{kind}-{seed}"
    summary = json.loads((root / f"{prefix}.json").read_text(encoding="utf8"))
    with gzip.open(root / f"{prefix}-0.jsonl.gz", "rt", encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == summary["offers"]
    assert sum(len(r["choices"]) * len(r["worlds"]) for r in rows) == summary["branches"]
    assert attribution(rows, kind) == summary["by_action"]
    assert fit(rows, kind) == summary["values"]
    assert compare(rows, kind) == summary["cross_validation"]
    if kind == "reward":
        assert attribution(rows, kind, against_skip=True) == summary["vs_skip"]


@torch.inference_mode()
def test_packed_mixed_floors_match_the_frozen_model():
    source = Path("experiments/silent-a0/fast-a0-a0-761992-512.jsonl.gz")
    with gzip.open(source, "rt") as f:
        rows = list(map(json.loads, islice(f, 24)))
    sim = Simulator(SimpleNamespace(batch=1, seed=34, device="cpu"))
    states = []
    for floor in (16, 33, 50):
        ep, row, t, _ = next(entrances(sim.game.schema, rows, floor))
        states.append(ep.observation())
        assert not ep.step(row["actions"][t])
        states.append(ep.observation())
    obs = {k: np.concatenate([x[k] for x in states]) for k in states[0]}
    encoded = sim.encode(obs)
    want = sim.actor(encoded)[0].numpy()
    actions, actual = BattleStudent(sim).scores(obs)
    np.testing.assert_array_equal(actions, encoded.actions.numpy())
    legal = actions >= 0
    assert np.isneginf(actual[~legal]).all()
    np.testing.assert_allclose(actual[legal], want[legal], atol=1e-4, rtol=1e-5)
