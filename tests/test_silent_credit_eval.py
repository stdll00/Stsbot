import gzip
import json
from copy import deepcopy

import pytest

from scripts.silent_credit_eval import ROOT, first_credit_change, panel, read_shard, stable
from scripts.silent_credit_report import card_swings, repeated, report, verify_actions
from stsbot.a20.environment import Runs


def test_promotion_requires_enough_distinct_starts_and_a_clear_majority():
    def sample(n, wins):
        return [
            {"game_seed": str(i), "act": 4 if i < wins else 3, "outcome": "DEATH"} for i in range(n)
        ]

    assert not stable(sample(128, 128))["promote"]
    assert not stable(sample(256, 140))["promote"]
    assert stable(sample(256, 160))["promote"]
    with pytest.raises(ValueError, match="distinct"):
        stable(sample(256, 160) + sample(1, 1))


def test_saved_shards_require_the_same_version_and_reward_rule(tmp_path):
    weights = json.loads((ROOT / "policy.json").read_text(encoding="utf8"))
    row = panel(ROOT, "credit", 0, 681205, 256, weights)[0]
    jobs = [("credit", 0, 681205, 0)]
    path = tmp_path / "sample.gz"

    def save(record):
        with gzip.open(path, "wt") as f:
            json.dump(record, f)

    save(row)
    assert read_shard(path, jobs, weights) == [row]
    with pytest.raises(ValueError, match="Incompatible"):
        read_shard(path, jobs, dict(weights, margin=0))
    save(dict(row, version="v1.7"))
    with pytest.raises(ValueError, match="Incompatible"):
        read_shard(path, jobs, weights)
    with pytest.raises(ValueError, match="Incomplete"):
        read_shard(path, jobs * 2, weights)


def test_credit_change_matches_the_first_different_action_and_terminal_effect():
    weights = json.loads((ROOT / "policy.json").read_text(encoding="utf8"))
    before = panel(ROOT, "live", 0, 681205, 256, weights)
    after = panel(ROOT, "credit", 0, 681205, 256, weights)
    game = Runs(1, 0, character="silent", ascension=0)
    base, row = before[189], after[189]
    assert row["index"] == 189
    t = first_credit_change(base, game.schema, weights)
    assert t == row["interventions"]["cards"][0][0]
    assert base["actions"][:t] == row["actions"][:t]
    assert base["actions"][t] != row["actions"][t]
    verify_actions(row, game, weights)
    assert card_swings([base], [row])[0]["delta_clear"] == 1
    bad = deepcopy(row)
    bad["interventions"]["cards"][0][-1] += 1
    with pytest.raises(ValueError, match="credit mismatch"):
        verify_actions(bad, game, weights)
    with pytest.raises(ValueError, match="Unexplained"):
        card_swings([base], [dict(row, interventions={"cards": []})])


def test_repeated_audit_requires_matching_seeds_and_covers_every_changed_run():
    weights = json.loads((ROOT / "policy.json").read_text(encoding="utf8"))
    credit = panel(ROOT, "credit", 0, 681205, 256, weights)
    result = repeated(ROOT, credit, 681206, 16)
    assert result["offers"] == sum(bool(r["interventions"]["cards"]) for r in credit)
    assert sum(result["totals"].values()) == 16 * result["offers"]
    with pytest.raises(ValueError, match="audit world"):
        repeated(ROOT, credit, 681207, 16)
    with pytest.raises(ValueError, match="Incomplete audit"):
        repeated(ROOT, credit, 681206, 15)
    expected = json.loads((ROOT / "report.json").read_text(encoding="utf8"))
    assert result == expected.pop("audit")
    assert report(ROOT, 681205, 256) == expected
