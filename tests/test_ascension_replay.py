import gzip
import json
from pathlib import Path

import pytest

from scripts.ascension_replay import LIVE, replay, verify


def sample(filename):
    with gzip.open(LIVE / filename, "rt", encoding="utf8") as stream:
        return json.loads(next(stream))


def test_heart_detection_replays_both_boss_layouts():
    low = sample("ironclad-a0.jsonl.gz")
    high = json.loads(Path("models/a20/heart.jsonl").read_text(encoding="utf8"))
    assert (low["floor"], high["floor"]) == (56, 57)
    for row in (low, high):
        assert replay(row) == {"act3_clear": 1, "act4": 1, "heart_reached": 1, "heart_killed": 1}


def test_minimal_record_dying_at_the_heart():
    row = sample("watcher-a0.jsonl.gz")
    fields = (
        "character",
        "seed",
        "index",
        "game_seed",
        "ascension",
        "actions",
        "act",
        "floor",
        "heart_killed",
        "outcome",
        "illegal_actions",
    )
    assert replay({k: row[k] for k in fields}) == {
        "act3_clear": 1,
        "act4": 1,
        "heart_reached": 1,
        "heart_killed": 0,
    }


def test_rejects_wrong_identity_actions_and_results():
    row = sample("watcher-a0.jsonl.gz")
    for change in (
        {"game_seed": 0},
        {"ascension": 20},
        {"actions": row["actions"][:-1]},
        {"actions": [-1, *row["actions"][1:]]},
        {"act": 3},
        {"floor": 56},
        {"outcome": "VICTORY"},
        {"illegal_actions": 1},
        {"heart_killed": 1},
        {"heart_start_hp": None},
        {"hp": 42},
    ):
        with pytest.raises(ValueError):
            replay(row | change)


def test_rejects_duplicate_runs(tmp_path):
    path = tmp_path / "runs.jsonl.gz"
    row = sample("defect-a0.jsonl.gz")
    with gzip.open(path, "wt", encoding="utf8") as stream:
        stream.write((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="non-contiguous"):
        verify(path)
