"""Counterfactual comparisons keep game seeds and later policy choices fixed."""

import json
from pathlib import Path

import numpy as np
import pytest

from stsbot.a20 import discover, heart
from stsbot.a20.environment import Runs


def test_mining_only_counts_first_eligible_choice_and_excludes_starters():
    root = Path(__file__).resolve().parents[1]
    record = json.loads((root / "models/a20/heart.jsonl").read_text())
    schema = Runs(1, 42).schema
    pairs = discover.opportunities(record, schema, False)
    assert pairs
    assert all(
        k.left.rstrip("+") not in ("Strike_R", "Bash", "Defend_R")
        and k.right.rstrip("+") not in ("Strike_R", "Bash", "Defend_R")
        for k in pairs
    )
    all_pairs = discover.opportunities(record, schema, True)
    assert len(pairs) < len(all_pairs)
    for c in all_pairs.values():
        assert record["actions"][c.step] == (c.left if c.chose_left else c.right)
        assert c.left != c.right


def test_candidate_orientation_and_support_depend_only_on_discovery():
    pair = discover.Pair(1, True, "A", "B")
    ex = {i: discover.Choice(i, 2, 3, i < 3) for i in range(10)}
    assert discover.candidates({pair: ex}, 8, 4) == [(10, 7, pair, False)]
    assert not discover.candidates({pair: ex}, 11, 4)
    ex[3].chose_left = True
    assert not discover.candidates({pair: ex}, 8, 4)


def test_probe_compares_playable_openings_same_seeds(monkeypatch):
    def policy(obs, screen):
        ids = np.flatnonzero(obs["mask"])
        plays = ids[(ids >= 1) & (ids < 71)]
        return int(plays[0] if len(plays) else ids[0])

    monkeypatch.setattr(heart, "select", policy)
    rows = discover.probe((2026, 0, "ironclad", 1, "Strike_R", "Defend_R"))
    assert rows and len({r["incoming"] for r in rows}) == len(rows)
    assert all(r["preferred_action"] != r["alternative_action"] for r in rows)
    reverse = discover.probe((2026, 0, "ironclad", 1, "Defend_R", "Strike_R"))
    assert [r["preferred_hp"] for r in rows] == [r["alternative_hp"] for r in reverse]


def test_signed_differences_exclude_ties_from_sign_test():
    def sample(hp):
        return {
            "preferred_hp": hp,
            "alternative_hp": 2,
            "preferred_potions": 1,
            "alternative_potions": 0,
            "preferred_won": 1,
            "alternative_won": 1,
            "preferred_followup": 0,
        }

    stats = discover.paired_stats([sample(4), sample(4), sample(2)])
    assert stats["sign_p"] == 0.5 and stats["tied"] == 1
    assert stats["mean_hp_delta"] == pytest.approx(1.333)
    assert stats["extra_potions"] == 3
