import hashlib
import json

import pytest
import torch

from scripts.ascension_train import train
from scripts.model_versions import MODELS
from stsbot.a20.student import Student


def test_matched_ppo_arms_keep_the_released_backbone(tmp_path):
    source = MODELS["watcher"]
    original = Student.load(source, "watcher")
    schedules = {"ladder": [0, 5, 10, 15, 20], "direct": [20] * 5}
    rates = {}
    for arm, levels in schedules.items():
        output = tmp_path / arm
        train(output, arm, "watcher", seed=47, updates_per_stage=1, envs=2, horizon=4)
        job = json.loads((output / "job.json").read_text())
        assert job["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        rows = [json.loads(line) for line in (output / "stages.jsonl").read_text().splitlines()]
        assert [r["ascension"] for r in rows] == levels
        assert [r["stage_seed"] for r in rows] == list(range(47, 52))
        assert [r["decisions"] for r in rows] == [8, 16, 24, 32, 40]
        rates[arm] = [r["lr"] for r in rows]
        for row in rows:
            path = output / row["checkpoint"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        model = Student.load(output / "stage-5.npz", "watcher")
        assert not torch.equal(original.refine.value[0].weight, model.refine.value[0].weight)
        for key, tensor in original.state_dict().items():
            if not key.startswith("refine."):
                assert torch.equal(model.state_dict()[key], tensor)
    assert rates["ladder"] == rates["direct"]
    assert rates["ladder"][0] > rates["ladder"][-1]


def test_stage_seeds_must_all_be_training_seeds(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        train(tmp_path / "bad", "ladder", "watcher", 2**63 - 4, 1, 2, 4)
