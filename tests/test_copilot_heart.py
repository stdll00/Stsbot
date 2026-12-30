"""Heart search decisions persist across automatic and interactive A20H sessions."""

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
    start = next(
        r["start"] for r in json.loads((DATA / "heart.json").read_bytes()) if r["index"] == 3938
    )
    with gzip.open(DATA / "deck.jsonl.gz", "rt", encoding="utf8") as f:
        row = next(r for r in map(json.loads, f) if r["index"] == 3938)
    log = pilot.initial(20, row["seed"], row["index"], automatic, deck=True, heart=True)
    log["tactics"] = True
    if not automatic:
        log["strategy"] = True
    game = pilot.restore(log)
    for i, action in enumerate(row["actions"][:start]):
        if pilot.current(game)["mask"].sum() == 1:
            log["forced"].append(i)
        assert not pilot.apply(game, action)
        log["actions"].append(action)
    policy = pilot.Policy(game, tactics=True, deck=True, heart=True)
    return game, log, policy


def test_heart_plan_preserves_manual_override_and_rejects_invalid_comparison(
    tmp_path, monkeypatch, capsys
):
    game, log, policy = opening()
    pilot.advance(game, log, policy)
    assert log["model_id"].endswith("/tactics-v1/deck-v1/heart-v1")
    prompt = pilot.brief(pilot.restore(log), log)
    assert prompt["reason"] == "boss_opening" and prompt["heart_checks"] == 1
    (plan,) = log["heart_plans"]
    assert plan == prompt["heart_plan"] and plan["pick"] == prompt["proposal"]
    assert plan["pick"] in {o["action"] for o in plan["options"]}
    wrong = deepcopy(log)
    wrong["heart_plans"][0]["options"][0]["wins"] = plan["samples"] + 1
    assert pilot.token(wrong) != prompt["at"]
    with pytest.raises(ValueError, match="Invalid Heart option"):
        pilot.restore(wrong)
    with pytest.raises(ValueError, match="Heart plan checkpoint"):
        pilot.restore(dict(log, heart_plans=[]))
    with pytest.raises(ValueError, match="heart mode"):
        pilot.restore(dict(log, model_id=log["model_id"].removesuffix("/heart-v1")))

    path = tmp_path / "heart.json"
    pilot.save(path, log, None)
    pick = next(
        a for a in np.flatnonzero(pilot.current(game)["mask"]) if a != plan["pick"] and a != 0
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pilot",
            str(path),
            "--reply",
            prompt["at"],
            str(pick),
            "Try another line",
            "--control",
            "1",
        ],
    )
    pilot.main()
    assert json.loads(capsys.readouterr().out)["reason"] == "boss_control"
    saved = json.loads(path.read_bytes())
    assert saved["reviews"][-1]["heart_plan"] == plan
    assert saved["actions"][plan["step"]] == saved["reviews"][-1]["choice"] == pick
    pilot.restore(saved)


def test_automatic_heart_log_replays_without_search(monkeypatch):
    game, log, policy = opening(automatic=True)
    pilot.advance(game, log, policy)
    assert log["heart_plans"] and not log["reviews"]
    assert all(log["actions"][p["step"]] == p["pick"] for p in log["heart_plans"])
    monkeypatch.setattr(type(policy.heart), "plan", lambda *args: pytest.fail("Unexpected search"))
    assert pilot.restore(log).result(0) == game.result(0)
    log["heart_plans"][0]["turn"] += 1
    with pytest.raises(ValueError, match="Invalid Heart plan"):
        pilot.restore(log)


def test_heart_flag_requires_new_a20_session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "session.json"
    args = ["pilot", str(path), "--heart", "--new", "19", "--seed", "3"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        pilot.main()
    assert error.value.code == 2 and "--heart requires --new 20" in capsys.readouterr().err
    args[4] = "20"
    pilot.main()
    assert json.loads(capsys.readouterr().out)["heart_checks"] == 0
    saved = json.loads(path.read_bytes())
    assert saved["heart"] and saved["model_id"].endswith("/heart-v1")
    assert saved["heart_plans"] == [] and "heart_plan" not in saved["pending"]
