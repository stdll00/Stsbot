import json

import pytest

from scripts.silent_battle_futures import keep
from scripts.silent_futures import choose
from scripts.silent_oracle import read, seeds
from scripts.verify_silent_oracle import DATA, compare


def test_split_is_disjoint_and_student_uses_test():
    train = seeds("train", 512)
    test = seeds("test", 512)
    assert len(set(train + test)) == 1024
    assert seeds("student", 512) == test


def test_pruning_keeps_reference_and_breaks_ties_by_hp():
    reference = [[0, 0, 0]]
    assert keep([reference, [[1, 1, 22]], [[1, 1, 24]]]) == [0, 2]
    assert keep([reference, [[1, 1, 3]], [[1, 0, 54]]]) == [0, 1]
    assert keep([reference, [[1, 0, 1]], [[0, 0, 0]]]) == [0, 1]


def test_map_switch_needs_consistent_advantage():
    assert choose([[0, 1], [0, 1], [1, 1], [1, 1]]) == 0
    assert choose([[1, 1.01]] * 4) == 0
    assert choose([[1, 1.1]] * 3 + [[1, 1]]) == 1


def test_pairing_rejects_missing_duplicate_or_wrong_seed():
    a = {"index": 1, "seed": "123"}
    for b in [[], [a, a], [dict(a, seed="999")]]:
        with pytest.raises(ValueError, match="Unpaired"):
            compare([a], b)


def test_fixed_win_and_combat_changes_are_distinct():
    rows = read(DATA / "lines.jsonl.gz")
    wins = [r for r in rows if r["heart_killed"]]
    assert len({r["seed"] for r in rows}) == 1
    assert len(wins) == 5
    fixed = [r for r in wins if all(c[1] == "CARD_REWARD" for c in r["changes"])]
    assert len(fixed) == 1
    assert [c[2] for c in fixed[0]["changes"]] == [5, 39]
    assert fixed[0]["hp"] == 13
    stats = json.loads((DATA / "summary.json").read_text(encoding="utf8"))
    assert stats["fixed_oracle"]["wins"] == 1
    assert stats["student"]["games"] == stats["test"]["games"] == 512
