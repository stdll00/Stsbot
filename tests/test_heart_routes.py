import pytest
import torch
from sts_env import EVAL_BIT

from scripts.heart_learning import panels, routes, streams
from scripts.heart_learning.files import read, write


def past(folder, i, spec, *, entrants, matched, seconds):
    root = folder.parent / f"{i:03d}/supply"
    write(
        root / "cohort.json",
        {"n": spec["n"], "reached": {"56": entrants}, "seconds": seconds},
    )
    write(
        root / "reference.jsonl.gz",
        [
            {
                "reference": {"stats": {"seconds": 2}},
                "wins": {"baseline": [1]} if n < matched else {},
                "losses": [[0]],
            }
            for n in range(entrants)
        ],
    )
    return {"round": i, "proposal": {"supply": spec}}


def test_extra_training_route_requires_sparse_entrances_and_follows_measured_yield(tmp_path):
    folder = tmp_path / "014"
    raw = panels.plan("silent", "train", 3)
    initial = panels.plan("silent", "train", 2)
    history = [past(folder, 8, initial, entrants=3, matched=0, seconds=4000)]
    assert routes.select(raw, folder, history) == raw
    extended = {"round": 13, "proposal": {"extend_dev": panels.plan("silent", "dev", 2)}}
    history.append(extended)
    selected = routes.select(raw, folder, history)
    assert selected["training_route"] == "combined"
    assert selected["route_evidence"] == [
        {"route": "keys", "starts": 65536, "entrances": 3, "matched": 0, "seconds": 4006}
    ]
    assert panels.seeds(selected) == panels.seeds(raw)[:8192]
    assert len(routes.draft_starts()) == 512
    with pytest.raises(ValueError, match="Repeated"):
        streams.count_distinct(
            [
                ("prior_training", routes.draft_starts()),
                ("dev", [routes.draft_starts()[1] | EVAL_BIT]),
            ]
        )
    for change in ({"split": "dev"}, {"draft": "changed"}, {"character": "defect"}):
        with pytest.raises(ValueError, match="training route"):
            panels.seeds(dict(selected, **change))
    next_group = panels.plan("silent", "train", 4)
    empty = past(folder, 14, selected, entrants=0, matched=0, seconds=600)
    assert "training_route" not in routes.select(next_group, folder, [*history, empty])
    good = past(folder, 14, selected, entrants=2, matched=1, seconds=600)
    assert routes.select(next_group, folder, [*history, good])["training_route"] == "combined"
    plenty = past(folder, 8, initial, entrants=16, matched=1, seconds=4000)
    assert routes.select(raw, folder, [plenty, extended]) == raw


def test_route_actual_starts_and_simulated_decisions_are_counted_separately(tmp_path):
    folder = tmp_path / "014"
    history = [
        past(folder, 8, panels.plan("silent", "train", 2), entrants=0, matched=0, seconds=1500),
        {"round": 13, "proposal": {"extend_dev": {}}},
    ]
    plan = routes.select(panels.plan("silent", "train", 3), folder, history)
    # An isolated training stream and a tiny block for the integration test.
    spec = dict(plan, master="71904831", n=3, width=6, block=3)
    torch.set_num_threads(1)
    cases, stats = panels.collect(folder, spec, "cuda")
    assert read(folder / "plan.json")["device"] == "cpu"
    assert stats["n"] == 3 and stats["reached"]["56"] == len(cases)
    rows = read(folder / "runs.jsonl.gz")
    assert [r["index"] for r in rows] == [0, 1, 2]
    assert stats["calls"] == sum(r["steps"] for r in rows)
    assert stats["simulated_steps"] >= stats["forecast_samples"] >= stats["forecasts"]
    assert stats["worker_seconds"] > 0
    assert panels.inspect(folder, spec) == (cases, stats)
    del rows[0]["block_simulated_steps"]
    write(folder / "runs.jsonl.gz", rows)
    with pytest.raises(ValueError, match="route costs"):
        panels.inspect(folder, spec)
