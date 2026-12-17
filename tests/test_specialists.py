"""A character's sampler, training set and replay must agree about the policy."""

from pathlib import Path

import numpy as np
import pytest
from sts_env import train_seed

from stsbot.a20 import apprentice, heart
from stsbot.a20.benchmark import paired
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import play
from stsbot.a20.specialist import build
from stsbot.a20.student import Student

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("character", SEARCH_CHARACTERS)
def test_specialist_records_match_batched_choices_and_teacher(character):
    path = ROOT / "models/a20" / character / "tactical.npz"
    model = Student.load(path, character)
    game = Runs(2, 777, character=character)
    rules, planner = build(game)
    assert rules.character == character
    assert rules.expedition
    assert isinstance(planner.plan(np.array([False, False])), np.ndarray)
    records = apprentice.demonstrate(model, [int(train_seed(8421, 0, 0))], specialist=True)
    assert records[0]["teacher"] == "specialist"
    assert records[0]["illegal_actions"] == 0
    data = apprentice.examples(records, character, set())
    assert len(data.chosen) == records[0]["decisions"]
    batch = play(model, 2026, 2, 84, True, "specialist")
    heart._init(None, path, character)
    r = heart._play((2026, 85, character, "specialist"))
    row = heart.replay(r)
    assert r["strategy"] == "specialist"
    for field in ("hp", "floor", "act", "outcome", "decisions", "game_seed"):
        assert batch[1][field] == row[field]


def test_training_cannot_reuse_older_teacher(tmp_path):
    (tmp_path / "games.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="teacher"):
        apprentice.train_search(tmp_path, "watcher", 17, 2, 1, 1, 1, reuse=True, specialist=True)


def test_pair_act_three_separately():
    original = [
        {"act": a, "character": "defect", "seed": 3, "index": i, "game_seed": i}
        for i, a in enumerate((1, 2, 2, 3))
    ]
    updated = [dict(r, act=a) for r, a in zip(original, [2, 3, 4, 2], strict=True)]
    assert paired(original, updated, act=3)[:2] == (2, 1)
    assert paired(original, updated)[:2] == (1, 0)


@pytest.mark.parametrize("character", SEARCH_CHARACTERS)
def test_best_specialist_run_replays_with_selected_checkpoint(character):
    folder = ROOT / "experiments/characters/specialist"
    model = ROOT / "models/a20" / character / "specialist.npz"
    (record,) = heart.read_records(
        [folder / f"{character}-trained.jsonl"], model, 2026, character=character
    )
    assert record["strategy"] == "specialist"
    assert heart.replay(record)["act"] >= 3
