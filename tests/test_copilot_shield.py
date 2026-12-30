"""Shield and Spear comparisons in automatic and resumable Silent sessions."""

import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts import silent_copilot as pilot

DATA = Path("experiments/silent-deck")


def opening(*, automatic=False):
    # Use the same public prefix for both modes, without rerunning the climb.
    runs = json.loads((DATA / "act4.json").read_bytes())
    start = next(
        r["shield_spear"]["step"] for r in runs if r["variant"] == "deck" and r["index"] == 3938
    )
    with gzip.open(DATA / "deck.jsonl.gz", "rt", encoding="utf8") as f:
        row = next(r for r in map(json.loads, f) if r["index"] == 3938)
    log = pilot.initial(
        20, row["seed"], row["index"], automatic, deck=True, heart=True, shield=True
    )
    log["tactics"] = True
    if not automatic:
        log["strategy"] = True
    game = pilot.restore(log)
    for i, action in enumerate(row["actions"][:start]):
        if pilot.current(game)["mask"].sum() == 1:
            log["forced"].append(i)
        assert not pilot.apply(game, action)
        log["actions"].append(action)
    return game, log, pilot.Policy(game, tactics=True, deck=True, heart=True, shield=True)


def test_shield_plan_review_resume_and_override(tmp_path, monkeypatch, capsys):
    game, log, policy = opening()
    pilot.advance(game, log, policy)
    assert log["model_id"].endswith("/tactics-v1/deck-v1/heart-v1/shield-v1")
    prompt = pilot.brief(pilot.restore(log), log)
    assert prompt["shield_checks"] == 1 and prompt["heart_checks"] == 0
    (plan,) = log["shield_plans"]
    assert plan == prompt["shield_plan"] and plan["pick"] == prompt["proposal"]
    wrong = deepcopy(log)
    wrong["shield_plans"][0]["options"][0]["wins"] = plan["samples"] + 1
    assert pilot.token(wrong) != prompt["at"]
    with pytest.raises(ValueError, match="Invalid Shield option"):
        pilot.restore(wrong)
    for key, value in (("reason", "unknown"), ("horizon", 2)):
        wrong = deepcopy(log)
        wrong["shield_plans"][0][key] = value
        wrong["pending"]["shield_plan"][key] = value
        with pytest.raises(ValueError, match="Invalid Shield plan"):
            pilot.restore(wrong)
    with pytest.raises(ValueError, match="Shield plan checkpoint"):
        pilot.restore(dict(log, shield_plans=[]))
    with pytest.raises(ValueError, match="shield mode"):
        pilot.restore(dict(log, model_id=log["model_id"].removesuffix("/shield-v1")))

    path = tmp_path / "shield.json"
    pilot.save(path, log, None)
    pick = next(
        a for a in np.flatnonzero(pilot.current(game)["mask"]) if a != plan["pick"] and a != 0
    )
    args = ["pilot", str(path), "--reply", prompt["at"], str(pick), "Change target", "--follow"]
    monkeypatch.setattr(sys, "argv", args)
    pilot.main()
    assert json.loads(capsys.readouterr().out)["shield_checks"] >= 1
    saved = json.loads(path.read_bytes())
    assert saved["reviews"][-1]["shield_plan"] == plan
    assert saved["actions"][plan["step"]] == saved["reviews"][-1]["choice"] == pick
    pilot.restore(saved)


def test_automatic_shield_plan_replays_without_search(monkeypatch):
    game, log, policy = opening(automatic=True)
    pilot.advance(game, log, policy)
    assert log["shield_plans"] and not log["reviews"]
    assert all(log["actions"][p["step"]] == p["pick"] for p in log["shield_plans"])
    monkeypatch.setattr(type(policy.shield), "plan", lambda *args: pytest.fail("Unexpected search"))
    assert pilot.restore(log).result(0) == game.result(0)
    log["shield_plans"][0]["turn"] += 1
    with pytest.raises(ValueError, match="Invalid Shield plan"):
        pilot.restore(log)


def test_shield_flag_requires_new_a20_session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "session.json"
    args = ["pilot", str(path), "--shield", "--new", "19", "--seed", "3"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        pilot.main()
    assert error.value.code == 2 and "--shield requires --new 20" in capsys.readouterr().err
    args[4] = "20"
    pilot.main()
    assert json.loads(capsys.readouterr().out)["shield_checks"] == 0
    saved = json.loads(path.read_bytes())
    assert saved["shield"] and saved["model_id"].endswith("/shield-v1")
    assert saved["shield_plans"] == [] and "shield_plan" not in saved["pending"]
