"""Every character has an isolated train/play/replay path, including offline training."""

from pathlib import Path

import pytest
import torch
from sts_env import vocab_names

from stsbot.a20 import heart
from stsbot.a20.characters import PROFILES
from stsbot.a20.environment import Runs
from stsbot.a20.student import Encoder, Student
from stsbot.a20.tune import tune


@pytest.mark.parametrize(
    "name,starter",
    [("ironclad", "Bash"), ("silent", "Neutralize"), ("defect", "Zap"), ("watcher", "Eruption")],
)
def test_character_starter_features_training_and_replay(name, starter, tmp_path):
    game = Runs(2, 71, character=name)
    schema = game.schema
    cards = game.observe()["cards"][:, :, schema.col("cards", "card_id")]
    assert (cards == vocab_names()["card"].index(starter) + 1).any(1).all()
    x = Encoder(schema, name)(game.observe())
    assert x.state.shape[1] == {"ironclad": 67, "silent": 71, "defect": 148, "watcher": 72}[name]
    assert torch.isfinite(x.state).all()
    path = PROFILES[name].directory(tmp_path) / "student.npz"
    tune(None, path, 42, updates=1, envs=4, horizon=16, character=name)
    heart._init(None, path, name)
    record = heart.run(2026, 0, heart.select, name)
    assert heart.replay(record)["character"] == name
    with pytest.raises(ValueError, match="Character mismatch"):
        Student.load(path, "silent" if name == "ironclad" else "ironclad")


def test_models_and_teachers_are_character_specific():
    models = Path(__file__).resolve().parents[1] / "models/a20"
    assert len({p.directory(models) for p in PROFILES.values()}) == 4
    for name, profile in PROFILES.items():
        if name == "ironclad":
            assert heart.is_transfer(models / "transfer.npz", name)
        else:
            with pytest.raises(ValueError, match="No teacher registered"):
                profile.teacher_dir()
            with pytest.raises(ValueError, match="Character mismatch"):
                heart.is_transfer(models / "transfer.npz", name)
            policy = Student.load(profile.directory(models) / "student.npz", name)
            assert policy.character == name


def test_mixed_characters_cannot_be_pooled(tmp_path):
    path = tmp_path / "games.jsonl"
    path.write_text(
        '{"index":0,"seed":7,"model_sha256":"x","character":"silent"}\n'
        '{"index":1,"seed":7,"model_sha256":"x","character":"watcher"}\n'
    )
    with pytest.raises(ValueError, match="Character mismatch"):
        heart.read_records([path])
