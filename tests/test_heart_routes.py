from pathlib import Path

import numpy as np
import pytest
import torch
from sts_env import EVAL_BIT
from sts_env._native import EnvEpisode

from scripts.heart_learning import panels, routes, streams
from scripts.heart_learning.files import digest, read, write
from scripts.watcher_fresh import generate
from stsbot.a20.environment import Runs, config_for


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
                "source": {"seed": str(i * 100 + n)},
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


def test_later_rescues_and_time_are_credited_to_the_original_training_route(tmp_path):
    folder = tmp_path / "024"
    normal = panels.plan("silent", "train", 2)
    early = past(folder, 8, normal, entrants=2, matched=0, seconds=3000)
    history = [early, {"round": 13, "proposal": {"extend_dev": {}}}]
    other = routes.select(panels.plan("silent", "train", 3), folder, history)
    for i in (14, 17, 20):
        history.append(past(folder, i, other, entrants=5, matched=0, seconds=1000))
    trial = {"round": 22, "proposal": {}}
    history.append(trial)
    for r in history:
        write(tmp_path / f"{r['round']:03}/teacher.jsonl.gz", [])
        r["teacher"] = digest([])
    plan = panels.plan("silent", "train", 6)
    assert routes.select(plan, folder, history)["training_route"] == "combined"
    win = {
        "seed": "800",
        "wins": {"recorded": [1]},
        "losses": [[0]],
        "labels": [1],
        "seconds": 12.5,
        "public": {"stats": {"seconds": 2}},
    }
    observations = [win, dict(win), dict(win, seed="other")]
    path = tmp_path / "022/teacher.jsonl.gz"
    write(path, observations)
    with pytest.raises(ValueError, match="evidence"):
        routes.select(plan, folder, history)
    trial["teacher"] = digest(observations)
    chosen = routes.select(plan, folder, history)
    assert "training_route" not in chosen
    assert chosen["route_exploration"] == 1
    costs = chosen["route_evidence"]
    assert costs[0]["matched"] == 0
    assert costs[0]["recovered"] == 1 and costs[0]["followup_seconds"] == 29
    assert all(c["recovered"] == c["followup_seconds"] == 0 for c in costs[1:])
    # Include failed probes too. Large follow-up costs can reverse the choice.
    observations.append(dict(win, losses=[], wins={}, labels=[], seconds=5000))
    write(path, observations)
    trial["teacher"] = digest(observations)
    assert routes.select(plan, folder, history)["training_route"] == "combined"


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


def test_deck_trial_is_training_only_and_competes_by_matches_per_second(tmp_path):
    folder = tmp_path / "028"
    raw = panels.plan("silent", "train", 9)
    history = [
        past(folder, 8, panels.plan("silent", "train", 2), entrants=3, matched=1, seconds=4200),
        {"round": 13, "proposal": {"extend_dev": {}}},
    ]
    combined = routes.select(panels.plan("silent", "train", 3), folder, history)

    def append(i, spec, matched, seconds):
        history.append(past(folder, i, spec, entrants=3, matched=matched, seconds=seconds))
        for r in history:
            write(tmp_path / f"{r['round']:03}/teacher.jsonl.gz", [])
            r["teacher"] = digest([])

    for i in (14, 17, 20, 26):
        append(i, combined, 0, 1000)
    assert routes.select(raw, folder, history).get("training_route") != "deck"
    append(27, combined, 1, 1000)
    plan = routes.select(raw, folder, history)
    assert plan["training_route"] == "deck"
    assert panels.seeds(plan) == panels.seeds(raw)[:8192]
    assert len(routes.boss_starts()) == 512 and len(routes.deck_pilot()) == 4096
    for prior in (routes.boss_starts(), routes.deck_pilot()):
        with pytest.raises(ValueError, match="Repeated"):
            panels.check_splits("silent", [prior[0] ^ EVAL_BIT], [], [])
    for update in (
        {"split": "dev"},
        {"seed_stream": "eval"},
        {"draft": "changed"},
        {"boss": "changed"},
        {"character": "watcher"},
    ):
        with pytest.raises(ValueError, match="training route"):
            panels.seeds(dict(plan, **update))
    append(28, plan, 0, 5000)
    selected = routes.select(panels.plan("silent", "train", 10), folder, history)
    assert "training_route" not in selected
    history.pop()
    append(28, plan, 1, 500)
    selected = routes.select(panels.plan("silent", "train", 10), folder, history)
    assert selected["training_route"] == "deck"
    assert selected["route_evidence"][-1]["matched"] == 1

    spec = dict(plan, master="71904832", n=6, width=3, block=6)
    torch.set_num_threads(1)
    dest = tmp_path / "integration"
    cases, stats = panels.collect(dest, spec, "cpu")
    assert stats["reviews"] >= stats["changed_actions"] > 0
    assert stats["simulated_steps"] == 0 and stats["training_route"] == "deck"
    assert panels.inspect(dest, spec) == (cases, stats)
    rows = read(dest / "runs.jsonl.gz")
    assert [r["index"] for r in rows] == list(range(6))
    rows[0]["simulated_steps"] = 1
    write(dest / "runs.jsonl.gz", rows)
    with pytest.raises(ValueError, match="rescue costs"):
        panels.inspect(dest, spec)


def test_silent_deck_reviews_only_active_slots_and_protects_keys(monkeypatch):
    game = Runs(2, 2026, character="silent")
    guard = routes.SilentDeckGuard(game)
    obs = game.observe()
    obs["scalars"][:, guard.deck.s["decision_kind"]] = guard.deck.kinds[0]
    obs["mask"][:] = 0
    obs["mask"][:, :2] = 1
    moves = np.zeros(2, dtype=int)
    active = np.array([False, True])
    monkeypatch.setattr(guard.deck, "review", lambda *_: {"proposal": 1})
    monkeypatch.setattr(guard.keys, "restrict", lambda *_: ("sapphire", obs["mask"][1]))
    with pytest.raises(ValueError, match="Unsafe"):
        guard.correct(obs, active, moves)
    assert not moves.any()
    monkeypatch.setattr(guard.keys, "restrict", lambda *_: None)
    guard.correct(obs, active, moves)
    assert moves.tolist() == [0, 1]
    assert guard.cost(0)["reviews"] == 0
    assert guard.cost(1) == {"reviews": 2, "changed_actions": 1, "simulated_steps": 0}
    assert not guard.costs.any()


def test_defect_training_route_requires_boss_losses_and_a_better_yield(tmp_path):
    raw = panels.plan("defect", "train", 3)
    initial = panels.plan("defect", "train", 2)
    folder = tmp_path / "009"
    assert routes.select(raw, folder, []) == raw
    trial = past(folder, 8, initial, entrants=12, matched=1, seconds=4000)
    panel = tmp_path / "008/supply/cohort.json"
    cohort = read(panel)
    cohort["reached"].update({"50": 1000, "55": 100})
    write(panel, cohort)
    assert routes.select(raw, folder, [trial]) == raw
    cohort["reached"]["55"] = 40
    write(panel, cohort)
    spec = routes.select(raw, folder, [trial])
    assert spec["training_route"] == "protect"
    assert panels.seeds(spec) == panels.seeds(raw)[:16384]
    for update in ({"split": "final"}, {"protection": {}}, {"character": "silent"}):
        with pytest.raises(ValueError, match="training route"):
            panels.seeds(dict(spec, **update))
    with pytest.raises(ValueError, match="evaluation stream"):
        next(generate({"split": "dev"}, "cpu", [5], 0, training_guard=routes.DefectGuard))
    poor = past(folder, 9, spec, entrants=2, matched=0, seconds=900)
    path = folder / "supply/cohort.json"
    write(path, dict(read(path), reached={"50": 250, "55": 12, "56": 2}))
    fourth = panels.plan("defect", "train", 4)
    assert "training_route" not in routes.select(fourth, folder, [trial, poor])
    improved = past(folder, 9, spec, entrants=2, matched=1, seconds=900)
    write(path, dict(read(path), reached={"50": 250, "55": 12, "56": 2}))
    assert routes.select(fourth, folder, [trial, improved])["training_route"] == "protect"


def test_defect_rescue_only_uses_the_active_public_slot_and_releases_the_pool():
    data = Path("experiments/heart-learning/records/defect/train/reference.jsonl.gz")
    source = next(r["source"] for r in read(data) if r["source"]["seed"] == "11492640950145892016")
    game = Runs(2, 2026, character="defect")
    guard = routes.DefectGuard(game)
    episode = EnvEpisode(config_for("defect"), int(source["seed"]))
    for move in source["baseline"][:739]:
        assert not episode.step(move)
    state = episode.observation()["scalars"][0]
    assert state[guard.s["floor"]] == 50
    actions = []
    for seed in (45, 94, 201):
        copy = episode.copy()
        copy.determinize(seed)
        game.env.load_episode(1, copy)
        obs = game.observe()
        for key, value in copy.observation().items():
            obs[key][1] = value[0]
        chosen = np.array([999, 0])
        assert obs["mask"][1, 0]
        active = np.array([False, True])
        for column, value in (("floor", 56), ("obs_overflow", 1), ("runic_dome", 1)):
            changed = dict(obs, scalars=obs["scalars"].copy())
            changed["scalars"][1, guard.s[column]] = value
            guard.correct(changed, active, chosen)
            assert not guard.cost(1)["reviews"]
        guard.correct(obs, active, chosen)
        assert chosen[0] == 999 and obs["mask"][1, chosen[1]] and not game.env.pool_live
        cost = guard.cost(1)
        assert cost["reviews"] == cost["changed_actions"] == 1 and cost["simulated_steps"] > 0
        assert not guard.cost(0)["reviews"] and not guard.cost(1)["reviews"]
        actions.append(chosen[1])
    assert len(set(actions)) == 1


def test_defect_training_generation_charges_only_real_or_simulated_steps_once(tmp_path):
    torch.set_num_threads(1)
    spec = dict(
        panels.plan("defect", "train", 3),
        training_route="protect",
        protection=routes.PROTECTION,
        width=3,
        n=3,
        block=3,
        master="71893",
    )
    cases, stats = panels.collect(tmp_path, spec, "cpu")
    assert panels.inspect(tmp_path, spec) == (cases, stats)
    rows = read(tmp_path / "runs.jsonl.gz")
    assert stats["n"] == len(rows) == 3 and stats["calls"] == sum(r["steps"] for r in rows)
    for name in ("reviews", "changed_actions", "simulated_steps"):
        assert stats[name] == sum(r[name] for r in rows)
    rows[0]["changed_actions"] = rows[0]["reviews"] + 1
    write(tmp_path / "runs.jsonl.gz", rows)
    with pytest.raises(ValueError, match="rescue costs"):
        panels.inspect(tmp_path, spec)
