"""Offline checks for the transfer student and its replayable evidence."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sts_env import eval_seed

from stsbot.a20 import backbone
from stsbot.a20.heart import replay, run, verify
from stsbot.a20.transfer import PolicyHead, load_examples, train


def test_encoder_never_reads_teacher_heads(tmp_path, monkeypatch):
    path = tmp_path / "models/pi3c10"
    path.mkdir(parents=True)
    (path / "agent.json").write_text('{"model":{}}')
    # Reading any of the forbidden object arrays with allow_pickle=False raises.
    forbidden = np.array([None], dtype=object)
    np.savez(
        path / "agent.npz",
        **{
            "encoder.kept": [1],
            "trunk.kept": [2],
            "featurizer.kept": [3],
            "w_pi.weight": forbidden,
            "w.2.weight": forbidden,
            "v.0.weight": forbidden,
            "w_tower.blocks.0": forbidden,
        },
    )

    def constructor(config, arrays):
        assert config["model"]["w_tower"] == 0
        assert {k for k, v in arrays.items() if v.size} == {
            "encoder.kept",
            "trunk.kept",
            "featurizer.kept",
        }
        return SimpleNamespace(w_pi=None, v1=None, v2=None)

    monkeypatch.setattr(backbone, "network_module", lambda root: SimpleNamespace(Net=constructor))
    assert vars(backbone.encoder(tmp_path)) == {}


def test_learn_screen_scores_and_exclude_validation_seeds(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.npz"
        moves = np.zeros((4, 256), dtype=np.float32)
        moves[:, 0] = [1, 0, 1, 0]
        np.savez(
            path,
            seed=i,
            context=np.zeros((2, 256), dtype=np.float32),
            moves=moves,
            sizes=[2, 2],
            scores=np.array([20, 10, -2, 8], dtype=np.float32),
            chosen=[0, 1],
            screens=[1, 5],
        )
        paths.append(path)
    examples = load_examples(paths, set())
    torch.testing.assert_close(examples.scores[:4], torch.tensor([5.0, -5.0, -5.0, 5.0]))
    model_path = tmp_path / "model.npz"
    train(paths, model_path, 1, 1, 777)
    policy = PolicyHead.load(model_path)
    context = np.zeros(256, dtype=np.float32)
    ids = np.array([8, 21])
    assert policy.pick(1, context, moves[:2], ids) == 8
    assert policy.pick(5, context, moves[:2], ids) == 21
    with pytest.raises(ValueError, match="Duplicate"):
        train([paths[0], paths[0]], model_path, 1, 1, 777)
    np.savez(paths[1], seed=eval_seed(2026, 0))
    with pytest.raises(ValueError, match="evaluation seed"):
        load_examples(paths, set())


def test_replay_rejects_forged_outcome_and_extra_or_missing_moves():
    record = run(51, 2, lambda obs, _: int(np.flatnonzero(obs["mask"])[0]))
    assert record["game_seed"] == int(eval_seed(51, 2))
    assert replay(record)["heart_killed"] == 0
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay(dict(record, heart_killed=1))
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay(dict(record, actions=record["actions"] + [0]))
    with pytest.raises(ValueError, match="Invalid action"):
        replay(dict(record, actions=record["actions"][:-1]))


def test_verify_requires_all_indices_and_one_model(tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"model")
    paths = []
    for i in (1, 0):
        r = run(42, i, lambda obs, _: int(np.flatnonzero(obs["mask"])[0]))
        r["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        path = tmp_path / f"{i}.jsonl"
        path.write_text(json.dumps(r) + "\n")
        paths.append(path)
    verify(paths, tmp_path / "results.csv", model, seed=42, episodes=2)
    assert len((tmp_path / "results.csv").read_text().splitlines()) == 3
    with pytest.raises(ValueError, match="range"):
        verify(paths, None, episodes=3)
    with pytest.raises(ValueError, match="duplicate"):
        verify(paths * 2, None)
    with pytest.raises(ValueError, match="seed mismatch"):
        verify(paths, None, seed=12)
    model.write_bytes(b"different")
    with pytest.raises(ValueError, match="fingerprint"):
        verify(paths, None, model)


def test_bundled_heart_kill_replays_without_the_teacher():
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "models/a20"
    record = json.loads((folder / "heart.jsonl").read_text())
    assert (
        record["model_sha256"] == hashlib.sha256((folder / "transfer.npz").read_bytes()).hexdigest()
    )
    result = replay(record)
    assert result["heart_killed"] == 1 and result["keys"] == 3
    assert result["ascension"] == 20 and result["start_floor"] == 0
    assert result["last_encounter"] == "The Heart" and result["illegal_actions"] == 0
