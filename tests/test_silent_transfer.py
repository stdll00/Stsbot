import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sts_env import eval_seed

from scripts import silent_transfer as transfer
from scripts import silent_upstream as upstream


def examples(path, runs):
    rng = np.random.default_rng(3)
    sizes = np.tile([2, 5, 3], runs)
    data = {
        "kind": np.arange(len(sizes)) % 16,
        "group": np.arange(len(sizes)) % 3,
        "sizes": sizes,
        "context": rng.normal(size=(len(sizes), 256)).astype(np.float16),
        "moves": rng.normal(size=(sizes.sum(), 256)).astype(np.float16),
        "scores": rng.normal(size=sizes.sum()).astype(np.float32),
        "run": np.repeat(np.arange(runs), 3),
    }
    np.savez(path, **data)
    return data


def test_validation_runs_are_disjoint_and_moves_stay_with_their_choice(tmp_path):
    data = examples(tmp_path / "a.npz", 6)
    training, (validation,) = transfer.load([tmp_path / "a.npz"], 2)
    assert set(training.run.tolist()) == {0, 1, 2, 3}
    assert set(validation.run.tolist()) == {4, 5}
    # Choice 14 overall is choice 2 of the held out part and has three moves.
    context, moves, scores, real = validation_batch(validation, [2, 1])
    start = data["sizes"][:14].sum()
    assert real.sum(1).tolist() == [3, 5]
    assert np.array_equal(context[0].numpy(), data["context"][14].astype(np.float32))
    assert np.array_equal(moves[0, :3].numpy(), data["moves"][start : start + 3].astype(np.float32))
    assert np.array_equal(scores[0, :3].numpy(), data["scores"][start : start + 3])


def validation_batch(data, idx):
    if not torch.cuda.is_available():
        pytest.skip("Pinned batches need a GPU")
    return [x.cpu() for x in data.batch(torch.tensor(idx), "cuda")[2:]]


def test_loss_ignores_a_shared_offset_and_padding():
    scores = torch.tensor([[1.0, 2.0, -torch.inf], [0.5, -1.0, 3.0]])
    real = scores.isfinite()
    assert transfer.loss_of(scores + 7, scores, real, 0.1).item() == pytest.approx(0, abs=1e-6)
    worse = torch.tensor([[2.0, 1.0, -torch.inf], [0.5, -1.0, 3.0]])
    assert transfer.loss_of(worse, scores, real, 0.1).item() > 0.1


@pytest.mark.parametrize("groups", [1, 3])
def test_head_round_trip_and_wrong_backbone(tmp_path, groups):
    head = transfer.Head(rank=4, groups=groups)
    torch.nn.init.normal_(head.right)
    head.save(tmp_path / "head.npz")
    inputs = (torch.tensor([1, 9]), torch.tensor([0, 2]), torch.randn(2, 256))
    assert torch.equal(transfer.Head.load(tmp_path / "head.npz")(*inputs), head(*inputs))
    with np.load(tmp_path / "head.npz") as z:
        changed = {**z, "backbone": "other"}
    np.savez(tmp_path / "other.npz", **changed)
    with pytest.raises(ValueError, match="another feature extractor"):
        transfer.Head.load(tmp_path / "other.npz")


def test_paired_difference_counts_both_directions():
    old = [{"index": i, "seed": i, "heart_killed": k} for i, k in enumerate([1, 1, 1, 0])]
    new = [{"index": i, "seed": i, "heart_killed": k} for i, k in enumerate([1, 0, 0, 1])]
    result = transfer.compare(old, new)
    assert (result["gained"], result["lost"], result["difference"]) == (1, 2, -0.25)
    with pytest.raises(ValueError, match="different starts"):
        transfer.compare(old, new[:3])


def test_saved_runs_match_the_counts_and_the_model():
    folder = transfer.FOLDER
    rows = upstream.read(folder / "runs.jsonl.gz")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    assert [r["index"] for r in rows] == list(range(1024))
    assert all(r["seed"] == int(eval_seed(transfer.EVALUATION, r["index"])) for r in rows)
    assert {k: summary[k] for k in upstream.summarize(rows)} == upstream.summarize(rows)
    teacher = upstream.read(Path("experiments/silent-upstream/runs.jsonl.gz"))
    assert transfer.compare(teacher, rows) == summary["versus_teacher"]
    model = Path("models/a20/silent/transfer.npz")
    assert hashlib.sha256(model.read_bytes()).hexdigest() == summary["head"]
    transfer.Head.load(model)
