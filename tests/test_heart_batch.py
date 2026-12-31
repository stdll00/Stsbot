from types import SimpleNamespace

import numpy as np
import pytest
from sts_env import train_seed

from scripts.heart_learning import panels
from scripts.heart_learning.batch import BatchProgress, observation
from scripts.heart_learning.files import digest, read, write
from stsbot.a20.environment import CONFIG, Runs


def state(seeds):
    game = Runs(3, 2026, seeds, character="defect")
    return (
        game,
        np.arange(3),
        np.zeros(3, dtype=np.int32),
        np.empty((3, CONFIG["decision_cap"]), dtype=np.int32),
        np.zeros(3, dtype=bool),
        SimpleNamespace(costs=np.zeros((3, 3), dtype=np.int64)),
    )


def test_restore_strided_batch_with_reset_and_inactive_slots(tmp_path):
    seeds = [int(train_seed(431, 0, i)) for i in range(5)]
    plan = panels.plan("defect", "train", 2)
    path = tmp_path / "live.jsonl.gz"

    def progress(group=seeds, device="cpu", start=15):
        return BatchProgress(path, plan, device, start, group, interval=1)

    source = state([seeds[i] for i in (3, 1, 2)])
    game, positions, lengths, moves, reached, guard = source
    positions[:] = [3, 1, 5]
    live = [0, 1]
    original = progress()
    original.finished = [
        {"index": i, "steps": 265, "outcome": "DEATH", "floor": 17} for i in (17, 15)
    ]
    for step in range(5):
        actions = game.observe()["mask"].argmax(1)
        moves[live, step] = actions[live]
        lengths[live] += 1
        assert not game.step(actions)["terminated"].any()
    guard.costs[0] = [1, 42, 1]
    original.checkpoint(*source)
    assert path.exists()
    for bad in (progress(seeds[::-1]), progress(device="cuda"), progress(start=0)):
        with pytest.raises(ValueError, match="checkpoint"):
            bad.restore(*state(seeds[:3]))
    copy = state(seeds[:3])
    restored = progress()
    assert restored.restore(*copy) == original.finished
    assert restored.previous > 0 and np.array_equal(copy[-1].costs, guard.costs)
    assert copy[1].tolist() == positions.tolist() and copy[2].tolist() == lengths.tolist()
    assert copy[4].tolist() == reached.tolist()
    assert np.array_equal(copy[3][live, :5], moves[live, :5])
    for _ in range(4):
        for engine in (game, copy[0]):
            engine.step(engine.observe()["mask"].argmax(1))
        assert observation(copy[0], live) == observation(game, live)

    header, *rows = read(path)
    header["positions"][0] = 0
    write(path, [header, *rows])
    with pytest.raises(ValueError, match="checkpoint"):
        progress().restore(*state(seeds[:3]))
    header.pop("checksum")
    header["checksum"] = digest([header, rows])
    write(path, [header, *rows])
    with pytest.raises(ValueError, match="positions"):
        progress().restore(*state(seeds[:3]))
    header.pop("checksum")
    header.update(positions=positions.tolist(), observation=digest("different input"))
    header["checksum"] = digest([header, rows])
    write(path, [header, *rows])
    with pytest.raises(ValueError, match="observations"):
        progress().restore(*state(seeds[:3]))


def test_network_panel_counts_interrupted_segments_and_clears_only_complete_blocks(
    tmp_path, monkeypatch
):
    spec = dict(panels.plan("watcher", "train", 2), block=2, width=2, n=4)
    paths = []

    def generate(plan, device, seeds, start, *, progress, **kwargs):
        paths.append(progress.path)
        if not progress.path.exists():
            write(progress.path, [{"seconds": 19}])
            if start == 0:
                raise RuntimeError("interrupted")
        else:
            progress.previous = read(progress.path)[0]["seconds"]
        yield from (
            {"index": i, "steps": 265, "outcome": "DEATH", "floor": 17}
            for i in range(start, start + len(seeds))
        )

    monkeypatch.setattr(panels, "generate", generate)
    with pytest.raises(RuntimeError, match="interrupted"):
        panels.stage(tmp_path, spec, "cpu")
    assert len(paths) == 1 and paths[0].is_file()
    cases, stats = panels.collect(tmp_path, spec, "cpu")
    assert not cases and stats["seconds"] >= 19
    assert len(paths) == 3 and paths[0] == paths[1] != paths[2]
    assert all(not path.exists() for path in paths)
