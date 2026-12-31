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
    alone = deep.play((checkpoint, "watcher", 5, [0, 1], False, False))
    again = deep.play((checkpoint, "watcher", 5, [1], False, False))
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


@here
def test_another_character_is_refused(checkpoint):
    with pytest.raises(SystemExit):
        deep.play((checkpoint, "defect", 5, [0], False, False))
