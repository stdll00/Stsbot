import json
import os
import sys

import numpy as np
import pytest
import torch

deep = pytest.importorskip("a20train.deep")
from a20train import clone
from a20train.common import build, make_env

here = pytest.mark.skipif(
    "APOTHEOSIS" not in os.environ, reason="needs a checkout of Apotheosis v2.0.0"
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A small network that has learned nothing."""
    torch.manual_seed(1)
    env = make_env(1, 1, "watcher", 1)
    net = build("mlp", env)[0].state_dict()
    path = tmp_path_factory.mktemp("net") / "new.pt"
    torch.save({"net": net, "ema": net, "args": {"arch": "mlp", "character": "watcher"}}, path)
    return str(path)


@here
def test_fights_change_only_with_the_search(checkpoint):
    alone = deep.play((checkpoint, "watcher", 5, [0, 1], False, False, None))
    again = deep.play((checkpoint, "watcher", 5, [1], False, False, None))
    assert again[0]["actions"] == alone[1]["actions"]  # playing side by side changes nothing
    games = deep.Runs(2, 5, [r["game_seed"] for r in alone], "watcher")
    policy = deep.Policy(checkpoint, games)
    seen = {True: 0, False: 0}
    for _ in range(40):
        obs = games.observe()
        chosen = policy.actions(np.ones(2, bool))
        assert obs["mask"][np.arange(2), chosen].all()
        policy.deep, search = None, policy.deep
        plain = policy.actions(np.ones(2, bool))
        policy.deep = search
        kind = obs["scalars"][:, search.s["decision_kind"]]
        fight = np.isin(kind, search.kinds) & (obs["scalars"][:, search.s["turn"]] > 0)
        assert (chosen == plain)[~fight].all()
        for f, changed in zip(fight, chosen != plain, strict=True):
            seen[bool(f)] += int(changed)
        if (games.step(chosen)["terminated"] > 0).any():
            break
    assert seen[True] > 0


@here
def test_the_file_goes_on_and_teaches(checkpoint, tmp_path, monkeypatch):
    out = tmp_path / "runs.jsonl"
    for runs in ("1", "2"):
        more = ["--no-search", "--seed", "5", "--runs", runs, "--workers", "1"]
        monkeypatch.setattr(sys, "argv", ["deep", checkpoint, "--output", str(out), *more])
        deep.main()
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1]
    schema = make_env(1, 1, "watcher", 1).schema()
    games = clone.Games([str(out)], schema, ["scalars", "mask"], "watcher", None)
    games.replay(list(clone.read(out)))  # stops if a move does not replay


def test_a_file_goes_on_only_with_the_same_setup(tmp_path):
    path, same = tmp_path / "runs.jsonl", {"seed": 5, "checkpoint_sha256": "a"}
    assert deep.finished(path, same) == []
    whole = json.dumps({"index": 0, **same}) + "\n"
    path.write_text(whole + '{"index": 1, "se')
    assert [r["index"] for r in deep.finished(path, same)] == [0]
    assert path.read_text() == whole
    with pytest.raises(SystemExit, match="seed 5, not 6"):
        deep.finished(path, same | {"seed": 6})


def test_worlds_from_floor_50(tmp_path):
    assert deep.counts("32,64") == (32, 64) and deep.counts("same") is None
    for bad in ("1", "0,8", "8,0", "x"):
        with pytest.raises(ValueError):
            deep.counts(bad)
    path = tmp_path / "old.jsonl"
    path.write_text('{"index": 0, "seed": 5}\n')
    with pytest.raises(SystemExit, match="--late same"):
        deep.finished(path, {"seed": 5, "late": [32, 64]})


def test_the_final_seed_is_kept(monkeypatch, tmp_path):
    out = str(tmp_path / "x.jsonl")
    monkeypatch.setattr(sys, "argv", ["deep", "x.pt", "--seed", "88002", "--output", out])
    with pytest.raises(SystemExit, match="last check"):
        deep.main()


@here
def test_another_character_is_refused(checkpoint):
    with pytest.raises(SystemExit, match="plays watcher"):
        deep.play((checkpoint, "defect", 5, [0], False, False, None))
