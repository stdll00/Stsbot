import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sts_env import eval_seed

from stsbot.a20 import dagger
from stsbot.a20.transfer import PolicyHead
from stsbot.a20.transfer_data import pack_choices


def test_student_visits_own_states_and_teacher_only_labels(monkeypatch):
    stepped = []
    obs = {"mask": np.array([[1, 0, 1]]), "scalars": np.array([[2]])}
    env = SimpleNamespace(
        schema=SimpleNamespace(col=lambda *_: 0),
        observe=lambda: obs,
        step=lambda actions: stepped.extend(actions) or {"terminated": [True]},
        result=lambda _: {},
    )
    moves = np.zeros((2, 256))
    monkeypatch.setattr(dagger, "Runs", lambda *_: env)
    monkeypatch.setattr(dagger, "encoder", lambda _: (np.array([0, 2]), None, moves), raising=False)
    monkeypatch.setattr(PolicyHead, "load", lambda *_: SimpleNamespace(pick=lambda *_: 0))
    expert = SimpleNamespace(logits=lambda *_: np.array([1, -1e9, 5]))
    monkeypatch.setattr(dagger.teacher, "net", expert, raising=False)
    monkeypatch.setattr(dagger.teacher, "greedy", np.argmax, raising=False)
    row = dagger._sample((None, 0, "ironclad"))
    assert stepped == [0]
    assert row["chosen"] == [1]
    assert list(row["scores"]) == [1, 5]
    with pytest.raises(ValueError, match="Evaluation seeds"):
        dagger._sample((None, eval_seed(1, 0), "ironclad"))


def test_timed_training_keeps_validation_separate_and_writes_loadable_heads(tmp_path, monkeypatch):
    torch.manual_seed(10)
    model = PolicyHead()
    source = tmp_path / "source.npz"
    model.save(source)
    before = source.read_bytes()
    ids = np.array([2, 3])
    moves = np.zeros((2, 256), dtype=np.float32)
    moves[1, 0] = 1
    context = np.ones(256, dtype=np.float32)
    logits = np.array([-1e9, -1e9, 0, 1], dtype=np.float32)
    game = pack_choices([(ids, context, moves, 0, logits, 3)])
    batches = []

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks):
            batches.append({s for _, s, _ in tasks})
            return [game] * len(tasks)

    monkeypatch.setattr(dagger, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(dagger.teacher, "prepare", lambda *_: None)
    out = tmp_path / "job"
    dagger.train(None, source, out, 0, 2, 8501)
    assert source.read_bytes() == before
    assert len(batches[0]) == 8 and len(batches[1]) == 2 and batches[0].isdisjoint(batches[1])
    metrics = json.loads((out / "final.json").read_text())
    assert metrics["training_runs"] == 2
    assert metrics["best_agreement"] >= metrics["initial_agreement"]
    assert not torch.equal(
        PolicyHead.load(out / "latest.npz").adjust[-1].weight, model.adjust[-1].weight
    )
    PolicyHead.load(out / "best.npz")
    with pytest.raises(FileExistsError):
        dagger.train(None, source, out, 0, 2, 8501)
