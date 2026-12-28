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
from scripts.silent_offers import attribution, compare, fit, read_matched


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


@pytest.mark.parametrize("kind", ["event", "relic", "rare"])
def test_archived_offer_tables_are_derived_from_matched_outcomes(kind):
    root = Path("experiments/silent-wave/offers")
    prefix = f"fork-{kind}-681284"
    summary = json.loads((root / f"{prefix}.json").read_text(encoding="utf8"))
    with gzip.open(root / f"{prefix}-0.jsonl.gz", "rt", encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == summary["offers"]
    assert sum(len(r["choices"]) * len(r["worlds"]) for r in rows) == summary["branches"]
    assert attribution(rows, kind) == summary["by_action"]
    assert fit(rows, kind) == summary["values"]
    assert compare(rows, kind) == summary["cross_validation"]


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
