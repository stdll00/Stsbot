import json

import numpy as np
import pytest
import torch

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, paired, records, replay
from scripts.watcher_archive import primary as primary_cases
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.spear import DEATH, _review_end

SEED = "8580896726076867358"


@pytest.fixture
def entry(monkeypatch):
    threads = torch.get_num_threads()
    for module, keys in (
        (study.heart, ("model", "encoder")),
        (study, ("game", "pulse", "s", "enemy_hp")),
    ):
        for key in keys:
            monkeypatch.setattr(module, key, None, raising=False)
    try:
        study.setup()
        source = next(row for row in primary_cases() if row["seed"] == SEED)
        yield study.entrance(source)
    finally:
        torch.set_num_threads(threads)


def test_pulse_end_review_needs_a_safe_improvement_in_both_samples():
    actions = np.array([0, 1, 8, 9])
    values = np.array([[50, 25], [79, 200], [80, 55], [200, 20]])
    assert _review_end(actions, 0, values) == 8
    values[2, 1] -= 1
    assert _review_end(actions, 0, values) == 0
    values[0, 1] = values[1:, 1] = DEATH
    assert _review_end(actions, 0, values) == 0


def test_matching_replays_and_separate_counts():
    primary = records(DATA / "rows.jsonl.gz")
    continued = records(DATA / "continued.jsonl.gz")
    second = records(DATA / "repeat.jsonl.gz")
    extended = records(DATA / "extended.jsonl.gz")
    assert len(primary) == 408 and len(second) == 268
    assert primary.keys() == continued.keys() == extended.keys()
    assert primary.keys().isdisjoint(second)
    summary = json.loads((DATA / "report.json").read_text(encoding="utf8"))
    for panel, rows in (("primary", primary), ("repeat", second)):
        wins = {
            key: {s for s, r in rows.items() if r["stats"][key]["win"]}
            for key in ("control", "policy")
        }
        assert summary[panel]["relative_to_control"]["policy"] == paired(
            wins["control"], wins["policy"]
        )
        late = continued if panel == "primary" else second
        wins["continued"] = {s for s, r in late.items() if r["stats"]["continued"]["win"]}
        assert len(wins["continued"]) == 14
        assert summary[panel]["continued_vs_policy"] == paired(wins["policy"], wins["continued"])
        if panel == "primary":
            witnessed = {s for s, r in primary.items() if r["stats"]["best"]["win"]}
            assert wins["control"] | wins["policy"] <= witnessed
            assert len(witnessed) == 25
            assert len(witnessed | {s for s, r in extended.items() if r["actions"]}) == 33


def test_no_hidden_state_in_public_search(monkeypatch, entry):
    ep = entry
    expected = records(DATA / "rows.jsonl.gz")[SEED]
    game = study.game
    env = game.env

    class Guard:
        def pool_roots(self, slots, det_seeds, strict):
            assert det_seeds is not None
            assert len(set(det_seeds)) == len(slots)
            return env.pool_roots(slots, det_seeds, strict=strict)

        def __getattr__(self, key):
            return getattr(env, key)

    monkeypatch.setattr(game, "env", Guard())
    # Rebind pulse so that its simulations use the same guard.
    monkeypatch.setattr(study, "pulse", study.pulse_policy(game))

    def no_recorded(*args):
        pytest.fail("offline branch used in a live decision")

    monkeypatch.setattr(RecordedLines, "trace", no_recorded)
    monkeypatch.setattr(RecordedLines, "finish", no_recorded)
    moves, result = study.play(ep, public=True)
    assert moves == expected["policy"]
    assert (result["win"], result["end_turn"], result["end_hp"]) == (1, 7, 9)
    assert env.pool_live == 0
    assert replay(game, ep, moves, "public", result)[0] == 1
    moves, result = study.play(ep, public=True, later=True)
    assert moves == records(DATA / "continued.jsonl.gz")[SEED]["continued"]
    assert env.pool_live == 0
    replay(game, ep, moves, "continued", result)
    with pytest.raises(ValueError, match="illegal action"):
        replay(game, ep, [-1], "invalid")


def test_offline_witness_is_replayable_and_leaves_live_state_alone(entry):
    ep = entry
    study.restore(study.game, ep)
    before = {k: v.copy() for k, v in study.game.observe().items()}
    beam = RecordedLines(study.game)
    witness = beam.finish()
    assert witness == records(DATA / "extended.jsonl.gz")[SEED]["actions"]
    assert study.game.env.pool_live == 0
    for k, v in study.game.observe().items():
        np.testing.assert_array_equal(v, before[k])
    assert replay(study.game, ep, witness, "offline")[0] == 1
