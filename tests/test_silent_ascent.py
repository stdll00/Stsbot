import gzip
import json
from copy import deepcopy

import pytest
from sts_env import train_seed

from scripts.silent_ascent import Choices
from scripts.silent_ascent_report import compare, replay, report, training
from scripts.silent_credit_eval import ROOT, panel
from scripts.silent_relics import fit, offers
from stsbot.a20.environment import Runs


def test_paired_report_counts_each_seed_once():
    rows = [
        {"game_seed": str(i), "outcome": "DEATH", "act": 3, "floor": 50, "heart_killed": 0}
        for i in range(4)
    ]
    after = deepcopy(rows)
    rows[0]["act"] = 4
    after[1]["act"] = 4
    after[2]["outcome"] = "VICTORY"
    result = compare(after, rows)["metrics"]["clear"]
    assert (result["count"], result["gain"], result["loss"]) == (2, 2, 1)
    with pytest.raises(ValueError, match="Unpaired"):
        compare(after[::-1], rows)
    with pytest.raises(ValueError, match="distinct"):
        compare(rows + rows, rows + rows)


def test_training_pilot_replays_and_rejects_swapped_seeds(tmp_path):
    rows = training(ROOT, "route", 681211, 256)
    replay(rows[:1], None)
    rows[0]["game_seed"] = rows[1]["game_seed"]
    folder = tmp_path / "screen"
    folder.mkdir()
    with gzip.open(folder / "route-681211-1.jsonl.gz", "wt") as data:
        json.dump(rows[0], data)
    with pytest.raises(ValueError, match="screening"):
        training(tmp_path, "route", 681211, 1)


def test_relic_fit_is_paired_by_world_and_by_floor():
    clear = [54, 4, "DEATH", 0]
    loss = [42, 3, "DEATH", 0]
    row = {
        "parent": 5,
        "floor": 34,
        "names": ["a", "b", "c"],
        "worlds": [
            {"seed": str(train_seed(681202, 5, 68 + k)), "results": result}
            for k, result in enumerate(([clear, loss, loss], [clear] * 3))
        ],
    }
    result = fit([row], 2)
    # The second world has no advantage for any of the three choices.
    assert result["values"]["34"] == pytest.approx(
        {"a": 0.75 / 42, "b": -0.375 / 42, "c": -0.375 / 42}, abs=1e-6
    )
    assert result["differences"] == 1 and not result["values"]["17"]
    row["worlds"][1]["seed"] = "0"
    with pytest.raises(ValueError, match="seed"):
        fit([row], 2)


def test_relic_rule_uses_legal_options_and_retains_prior_on_ties():
    schema = Runs(1, 0, character="silent", ascension=0).schema
    episode, row = next(offers(schema, ROOT / "parents.jsonl.gz"))
    obs = {k: v[0] for k, v in episode.observation().items()}
    prior, alternative = row["choices"][:2]
    values = {"17": {row["names"][1]: 0.04}}
    rule = Choices(schema, "relic", values)
    assert rule.choose(obs, prior) == prior
    values["17"][row["names"][1]] = 0.05
    assert rule.choose(obs, prior) == alternative
    with pytest.raises(ValueError, match="Overlapping"):
        Choices(schema, "key_route")


@pytest.mark.parametrize(
    ("name", "arms"), [("route", ["climb-route"]), ("fast", ["fast-base", "fast-rest_draft"])]
)
def test_held_out_comparisons_match_saved_metrics(name, arms):
    expected = json.loads((ROOT / f"{name}.json").read_text(encoding="utf8"))
    actual = report(ROOT, arms, 681221, 512)
    for arm, record in actual["arms"].items():
        assert record["metrics"] == expected["arms"][arm]["metrics"]
        assert record["gate"] == expected["arms"][arm]["gate"]


def test_replay_checks_each_logged_change_against_the_public_state():
    rows = panel(ROOT, "fast-rest_draft", 0, 681221, 512, None)
    row = next(r for r in rows if r["interventions"]["moves"])
    rule = Choices(Runs(1, 0, character="silent", ascension=0).schema, "rest_draft")
    result = replay([row], rule)
    assert sum(result["interventions"].values()) == row["changes"]
    change = row["interventions"]["moves"][0]
    change[1] = change[2]
    with pytest.raises(ValueError, match="Incorrect intervention"):
        replay([row], rule)
