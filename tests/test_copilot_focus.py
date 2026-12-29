import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts import silent_copilot as pilot
from scripts.silent_copilot_eval import verify_finishes


def prefix(step, *, focus=True):
    """Use the public screen *before* a recorded Astra choice."""
    path = Path("experiments/silent-copilot/games.jsonl")
    first = json.loads(path.read_text(encoding="utf8").splitlines()[0])
    log = pilot.initial(first["ascension"], first["seed"], first["index"], focus=focus)
    game = pilot.restore(log)
    log["actions"] = first["actions"][:step]
    log["forced"] = [i for i in first["forced"] if i < step]
    log["reviews"] = [r for r in first["reviews"] if r["step"] < step]
    for action in log["actions"]:
        assert not pilot.apply(game, action)
    return game, log


def test_focus_skips_gremlin_nob_kill_and_keeps_legacy_checkpoints(tmp_path):
    old_game, old = prefix(60, focus=False)
    pilot.advance(old_game, old, pilot.Policy(old_game))
    assert old["pending"]["reason"] == "lethal_threat"
    assert "finishes" not in old and "forecast" not in old["pending"]
    assert pilot.token(old) != pilot.token(dict(old, finishes=[]))
    game, log = prefix(60)
    pilot.advance(game, log, pilot.Policy(game))
    assert len(log["actions"]) > 60
    assert log["actions"][60] == old["pending"]["proposal"]
    assert log["finishes"][0]["forecast"]["line"] == [23]
    assert 60 not in [r["step"] for r in log["reviews"]]
    completed, _ = verify_finishes(log)
    assert 60 in completed
    path = tmp_path / "focus.json"
    restored = json.loads(pilot.save(path, log, None))
    assert pilot.brief(pilot.restore(restored), restored) == pilot.brief(game, log)
    for change in (
        {"line": [23, 9999]},
        {"line": [True]},
        {"stable": False},
        {"wins": 2},
        {"hp_lost": True},
        {"resource_used": True},
        {"agreement": False},
        {"min_hp": 1},
    ):
        bad = deepcopy(log)
        bad["finishes"][0]["forecast"].update(change)
        with pytest.raises(ValueError, match="finish"):
            pilot.restore(bad)


def test_harmful_survivor_line_still_requires_a_reply():
    game, log = prefix(611)
    pilot.advance(game, log, pilot.Policy(game))
    r = log["pending"]
    assert r["step"] == 611 and r["proposal"] == 8
    assert r["forecast"]["min_hp"] == 1
    assert not log["finishes"] and r["reason"] == "lethal_threat"
    assert pilot.decide(game, log, pilot.token(log), 29, "死霊化＋で連撃を防ぐ") == 29


def test_live_policy_disagreement_always_interrupts_a_finish(monkeypatch):
    game, log = prefix(402)
    policy = pilot.Policy(game)
    # The forecast continues with another Defend. Ending the turn is also legal.
    moves = iter([8, 0])

    def change():
        action = next(moves)
        return action, {
            int(a): float(a == action) for a in np.flatnonzero(pilot.current(game)["mask"])
        }

    monkeypatch.setattr(policy, "suggest", change)
    pilot.advance(game, log, policy)
    assert log["finishes"][0]["forecast"]["line"][1] != 0
    assert log["actions"][402:] == [8]
    assert log["pending"]["step"] == 403 and log["pending"]["proposal"] == 0
    pilot.restore(log)
    bad = deepcopy(log)
    bad["finishes"][0]["forecast"]["line"][1] = 0
    with pytest.raises(ValueError, match="Wrong forecast length"):
        # Only the real turn ended here. A sample with more steps cannot be a match.
        verify_finishes(dict(bad, actions=[*bad["actions"], 0]))
    # An explicit follow-up cannot be swallowed by another eligible warning.
    record = log["finishes"].pop()
    log["pending"] = record
    log["actions"].pop()
    game = pilot.restore(log)
    policy = pilot.Policy(game)
    monkeypatch.setattr(pilot.Gate, "reason", lambda *args: "heavy_attack")
    monkeypatch.setattr(policy, "preview", lambda *_: pytest.fail("explicit follow-up"))
    pilot.advance(game, log, policy, (pilot.token(log), "ok", "確認"), follow=True)
    assert log["pending"]["step"] == 403 and not log["finishes"]


def test_protected_screens_and_automatic_baselines():
    with pytest.raises(ValueError):
        pilot.initial(17, 111, 17, automatic=True, focus=True)
    game, _ = prefix(60)
    gate = pilot.Gate(game.schema)
    obs = pilot.current(game)
    assert pilot.eligible_turn(gate, obs)
    st = obs["scalars"]
    st[gate.s["act"]] = 4
    assert not pilot.eligible_turn(gate, obs)
    st[gate.s["act"]] = 3
    st[gate.s["room_kind"]] = game.schema.code("room_symbol", "BOSS")
    assert not pilot.eligible_turn(gate, obs)
