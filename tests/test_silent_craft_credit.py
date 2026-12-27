import gzip
import json

import pytest
from sts_env import replay_episodes

from scripts.silent_ascent import Choices
from scripts.silent_ascent_report import compare
from scripts.silent_craft_credit import changes, fit_early, milestones, summarize
from scripts.silent_credit_eval import ROOT
from scripts.silent_summit import read
from stsbot.a20.environment import Runs, config_for

SUMMIT = ROOT.parent / "silent-summit"


@pytest.fixture(scope="module")
def pair():
    return [
        read(SUMMIT / f"fast-{profile}-a0-681235-1024.jsonl.gz")
        for profile in ("rest_draft", "rest_draft_craft")
    ]


def test_measured_gains_match_the_paired_archive(pair):
    before, after = pair
    report = json.loads((SUMMIT / "craft.json").read_text(encoding="utf8"))
    arm = report["arms"]["fast-rest_draft_craft-a0-681235-1024"]
    actual = compare(after, before)
    assert actual["metrics"] == arm["metrics"]
    assert actual["gate"] == arm["gate"]
    assert not actual["gate"]["promote"]


def test_repeated_panel_matches_all_recorded_metrics(pair):
    combined = json.loads((SUMMIT / "pooled.json").read_text(encoding="utf8"))
    before, after = [
        initial
        + [
            row
            for seed in combined["seeds"][1:]
            for row in read(SUMMIT / f"fast-{profile}-a0-{seed}-1024.jsonl.gz")
        ]
        for initial, profile in zip(pair, ("rest_draft", "rest_draft_craft"), strict=True)
    ]
    assert combined["seeds"] == [681235, 681236, 681237]
    assert len({r["game_seed"] for r in before}) == 3072
    assert compare(before, before) == combined["reference"]
    assert compare(after, before) == combined["candidate"]


def test_craft_credits_record_real_changes_and_reject_wrong_control(pair):
    schema = Runs(1, 0, character="silent", ascension=0).schema
    before, after = (rows[1] for rows in pair)
    cases = []
    for ep, old, outcomes, j in changes(schema, [before], [after], cases):
        assert ep.observation()["mask"][0, old]
        assert j == len(outcomes) - 1
    (record,) = cases
    assert record["steps"][0][0] == 43
    assert record["outcomes"][0] == milestones(before)
    assert record["outcomes"][-1] == milestones(after)
    assert len(record["outcomes"]) == len(record["steps"]) + 1
    wrong = {**before, "game_seed": "1"}
    with pytest.raises(ValueError, match="Unpaired"):
        list(changes(schema, [wrong], [after], []))


def test_attribution_distinguishes_paying_for_a_removal_from_selecting_a_card():
    cases = [
        {
            "steps": [
                [12, 3, "SHOP", "SKIP", "SHOP_PURGE"],
                [13, 3, "REMOVE", "Footwork", "Strike_G"],
            ],
            "outcomes": [[1, 0, 0], [0, 0, 0], [1, 1, 1]],
        }
    ]
    by_kind = summarize(cases)
    assert by_kind["PURGE"]["loss"] == [1, 0, 0]
    assert by_kind["REMOVE"]["gain"] == [1, 1, 1]


def test_fit_reproduces_early_policy_and_all_endpoints(pair):
    with gzip.open(SUMMIT / "craft-credit.json.gz") as stream:
        data = json.load(stream)
    cases = data["cases"]
    assert summarize(cases) == data["by_kind"]
    policy = json.loads((SUMMIT / "early.json").read_text(encoding="utf8"))
    assert {"panel_seed": 681235, **fit_early(cases)} == policy
    before, after = pair
    for case in cases:
        i = case["index"]
        assert case["outcomes"][0] == milestones(before[i])
        assert case["outcomes"][-1] == milestones(after[i])
    for j in range(3):
        assert sum(v["gain"][j] - v["loss"][j] for v in data["by_kind"].values()) == sum(
            milestones(b)[j] - milestones(a)[j] for a, b in zip(before, after, strict=True)
        )


@pytest.mark.parametrize(("index", "step", "veto"), [(0, 116, True), (1, 43, False), (3, 60, True)])
def test_fitted_shop_defers_only_on_learned_act_one_proposals(pair, index, step, veto):
    before, after = pair
    schema = Runs(1, 0, character="silent", ascension=0).schema
    policy = Choices(schema, "rest_draft_fitted")
    row = before[index]
    actions = row["actions"]
    ep = replay_episodes(
        config_for("silent", ascension=0),
        [int(row["game_seed"])],
        actions,
        [0, len(actions)],
        [step],
        num_threads=1,
    )[0][0]
    view = {k: v[0].copy() for k, v in ep.observation().items()}
    prior = actions[step]
    proposed = after[index]["actions"][step]
    assert prior != proposed
    assert policy.choose(view, prior) == (prior if veto else proposed)
    view["scalars"][schema.col("scalars", "floor")] = 18
    assert policy.choose(view, prior) == proposed
