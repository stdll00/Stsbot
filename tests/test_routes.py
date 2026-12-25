import hashlib
import json

import numpy as np
import pytest

from scripts import check_routes as routes
from scripts.check_offers import choose
from scripts.model_versions import (
    DOUBLE_VALUES,
    WATCHER_RETRAINED,
    boss_release,
    check_versions,
    deck_release,
    search_release,
    supply_release,
)


def test_new_watcher_releases_change_one_decision_at_a_time(tmp_path):
    info = check_versions()
    for other in ("ironclad", "silent", "defect"):
        assert deck_release(info, other) is None
        assert boss_release(info, other) is None
    hero = "watcher"
    baseline = search_release(info, hero)
    old = supply_release(info, hero)
    deck = deck_release(info, hero)
    trained = boss_release(info, hero)
    assert info["models"][hero]["version"] == "v1.7"
    assert deck == {
        **baseline,
        "version": "v1.12",
        "search": {**baseline["search"], "supplies": old["search"]["supplies"]},
    }
    assert old["search"] == {**deck["search"], "reserve": old["search"]["reserve"]}
    double = deck["search"]["double"]
    assert double["sha256"] == hashlib.sha256(DOUBLE_VALUES[hero].read_bytes()).hexdigest()
    digest = hashlib.sha256(WATCHER_RETRAINED.read_bytes()).hexdigest()
    assert digest != double["sha256"]
    expected = {**deck["search"], "double": {**double, "checkpoint": 168, "sha256": digest}}
    assert trained == {**deck, "version": "v1.13", "search": expected}
    path = tmp_path / "versions.json"
    info["bossTrial"][hero]["weights"]["sha256"] = double["sha256"]
    path.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="checkpoint"):
        check_versions(path)


def test_no_fewer_kills_in_either_development_cohort():
    scores = {
        "deck": [[3, 2, 90, 1, 1], [2, 1, 30, 0, 1]],
        "wide": [[3, 3, 140, 1, 3], [2, 1, 40, 0, 0]],
        "paired": [[3, 3, 110, 1, 1], [2, 1, 28, 0, 1]],
    }
    opts = {key: {"trials": 6 if key == "deck" else 12} for key in scores}
    assert choose(scores, opts) == "deck"
    scores["paired"][1][2] = 40
    assert choose(scores, opts) == "paired"


def test_retrained_network_is_bound_to_the_frozen_plan():
    plan = routes.read(routes.BOSS / "plan.json")
    plan["double"]["block"] += 1
    with pytest.raises(ValueError, match="checkpoint"):
        routes.validate_weights(plan)


def test_boss_counts_include_losses_and_do_not_cancel_switches():
    values = [
        [[50, 0, 0], [56, 30, 1]],
        [[57, 52, 1], [51, 0, 0]],
        [[56, 5, 0], [57, 7, 2]],
    ]
    report = routes.boss_report(4096, np.array(values))
    assert report["entrances"] == 3
    assert report["floors"] == {
        "51": [2, 3, 1, 0],
        "55": [2, 2, 1, 1],
        "56": [2, 2, 1, 1],
        "57": [1, 1, 1, 1],
    }
    assert report["common"] == {
        "count": 1,
        "hp": [5, 7],
        "increased": 1,
        "decreased": 0,
        "wins": [0, 1],
    }
    empty = routes.boss_report(4096, np.array(values[:2]))["common"]
    assert empty["count"] == 0 and empty["hp"] == [0, 0]
    assert report["hp"] == [57, 37]
    assert report["potions"] == [1, 3]


def test_two_sets_of_draws_cannot_share_an_evaluation_seed():
    deck = routes.read(routes.DECK / "plan.json")
    boss = routes.read(routes.BOSS / "plan.json")
    boss["masters"]["draw2"] = deck["masters"]["draw1"]
    with pytest.raises(ValueError, match="Overlap"):
        routes.assignments(deck, boss)


def test_future_draws_exclude_evaluation_and_every_training_block(monkeypatch):
    deck = routes.read(routes.DECK / "plan.json")
    boss = routes.read(routes.BOSS / "plan.json")
    training = routes.read(routes.BOSS / "training.json")
    unused = (1 << 61) + 123456789
    candidates = iter(
        [
            *deck["masters"].values(),
            *boss["masters"].values(),
            deck["development"]["master"],
            training["master"],
            training["master"] + (training["blocks"] - 1) * training["size"],
            unused,
        ]
    )
    monkeypatch.setattr(
        routes.seed_audit.secrets, "randbits", lambda n: next(candidates) - (1 << n)
    )
    assert routes.seed_audit.draw_master() == unused


def test_watcher_replays_scores_and_model_selection_are_reproducible():
    routes.check_reports()
