import gzip
import json
from copy import deepcopy
from itertools import islice

import pytest
from sts_env import eval_seed, train_seed

from scripts.defect_city import read
from scripts.defect_endgame import SOURCE
from scripts.defect_relic_value import check_results, comparison, evaluate, fit, offers, validate
from scripts.report_defect_relics import compare


def sample():
    with gzip.open(SOURCE / "parents.jsonl.gz", "rt") as stream:
        parents = list(islice(map(json.loads, stream), 14))
    with gzip.open(SOURCE / "city-relics.jsonl.gz", "rt") as stream:
        trials = list(islice(map(json.loads, stream), 3))
    return parents, trials


def test_relic_examples_are_complete_legal_a20h_wins():
    rows = read(SOURCE / "relic-wins.jsonl.gz")
    assert len({r["game_seed"] for r in rows}) == len(rows) == 3
    for r in rows:
        assert r["seed_type"] == "train" and r["ascension"] == 20
        assert train_seed(r["seed"], 0, r["index"]) == r["game_seed"]
        assert r["heart_killed"] and r["keys"] == 3 and not r["illegal_actions"]
    check_results(
        [
            (
                {"actions": [], "game_seed": r["game_seed"]},
                dict(r, action=r["actions"][0], actions=r["actions"][1:]),
            )
            for r in rows
        ]
    )


def test_report_requires_every_first_changed_decision():
    (changed,) = read(SOURCE / "relic-changes.jsonl.gz")[:1]
    before = read(SOURCE / "dev20.jsonl.gz")[: changed["index"] + 1]
    assert compare(before, [changed])["changed"] == {changed["relic"]: 1}
    with pytest.raises(ValueError, match="changed relic"):
        compare(before, [])
    with pytest.raises(ValueError, match="changed relic"):
        compare(before, [dict(changed, relic_step=0)])


def test_relic_positions_differ_by_act_and_include_skip():
    parents, trials = sample()
    (first,) = offers(parents[:1], 1)
    (second,) = offers(parents[:1], 2)
    assert first["step"] < second["step"] == trials[0]["step"]
    assert [b["relic"] for b in first["branches"]] == [
        "Coffee Dripper",
        "Tiny House",
        "Fusion Hammer",
        "SKIP",
    ]
    assert [b["relic"] for b in second["branches"]] == [
        "Empty Cage",
        "Pandora's Box",
        "Philosopher's Stone",
        "SKIP",
    ]
    with pytest.raises(ValueError, match="No boss relic"):
        offers(parents[1:2], 2)


def test_relic_trials_reconstruct_terminal_stats_and_check_complete_cohort():
    parents, trials = sample()
    groups = validate(parents, trials, 2)
    assert [g["index"] for g in groups] == [0, 12, 13]
    assert comparison(groups)["Runic Dome"]["first/gain"] == 1
    assert comparison(groups)["Runic Dome"]["first/loss"] == 0
    assert fit(groups)["Astrolabe"] > 0 > fit(groups)["Inserter"]
    shifted = deepcopy(groups)
    for i, g in enumerate(shifted):
        for b in g["branches"]:
            b["value"] += i + 1
    assert fit(groups) == fit(shifted)
    assert evaluate(groups, 0.1)["changed"] == 0
    with pytest.raises(ValueError, match="Missing"):
        validate(parents, trials[:-1], 2)
    wrong = deepcopy(trials)
    wrong[0]["branches"][0]["hp"] += 7
    with pytest.raises(ValueError, match="Incorrect boss relic result"):
        validate(parents, wrong, 2)
    wrong = deepcopy(trials)
    wrong[0]["branches"].pop()
    with pytest.raises(ValueError, match="offer or prefix"):
        validate(parents, wrong, 2)
    wrong = deepcopy(trials)
    wrong[0]["branches"][0]["actions"].pop()
    with pytest.raises(ValueError, match="continuation"):
        validate(parents, wrong, 2)
    parents[1]["game_seed"] = int(eval_seed(parents[1]["seed"], 1))
    with pytest.raises(ValueError, match="training"):
        validate(parents, trials, 2)


def test_out_of_fold_score_does_not_learn_its_own_outcome():
    parent = {
        "index": 11,
        "prior": 207,
        "branches": [
            {"action": 207, "relic": "x", "floor": 38, "value": 1.0},
            {"action": 208, "relic": "y", "floor": 57, "value": 20.0},
            {"action": 209, "relic": "z", "floor": 39, "value": 0.5},
            {"action": 240, "relic": "SKIP", "floor": 38, "value": 0.0},
        ],
    }
    assert evaluate([parent], 0)["changed"] == 0
    assert evaluate([parent, dict(parent, index=16)], 0)["changed"] == 0
    result = evaluate([parent, dict(parent, index=12)], 0)
    assert result["changed"] == result["fitted/57"] == 2 and result["prior/57"] == 0
