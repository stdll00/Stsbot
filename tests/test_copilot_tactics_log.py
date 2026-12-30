"""Reproduce checkpoints from the paired A20H evaluation."""

import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import eval_copilot_tactics as paired
from scripts import silent_copilot as pilot
from scripts.silent_copilot_turns import compare

DATA = Path("experiments/silent-strategy/tactics")


def recorded(index):
    with gzip.open(DATA / "tactics.jsonl.gz", "rt", encoding="utf8") as f:
        return next(row for row in map(json.loads, f) if row["index"] == index)


def before(index, step):
    row = recorded(index)
    log = dict(pilot.initial(20, row["seed"], index, focus=True), tactics=True, strategy=True)
    game = pilot.restore(log)
    log["actions"] = row["actions"][:step]
    log["forced"] = [i for i in row["forced"] if i < step]
    for key in ("reviews", "blocks", "finishes"):
        log[key] = [item for item in row.get(key, []) if item["step"] < step]
    for a in log["actions"]:
        assert not pilot.apply(game, a)
    return game, log, pilot.Policy(game, tactics=True)


def test_supported_draw_is_the_actual_proposal_even_with_explicit_review():
    game, log, policy = before(58, 103)
    log["review_rewards"] = True
    pilot.advance(game, log, policy)
    item = log["pending"]
    assert item["reason"] == "deck_pivot"
    assert item["pivot"]["wave7"] == 240
    assert item["pivot"]["discard_payoffs"] == ["Eviscerate"]
    assert item["proposal"] == 121 and "Acrobatics" in item["suggested"]
    pilot.restore(log)
    assert not list(compare(log))
    with pytest.raises(ValueError, match="tactics mode"):
        pilot.restore(dict(log, tactics=False))
    wrong = deepcopy(log)
    wrong["pending"].update(proposal=240, suggested="SKIP")
    with pytest.raises(ValueError, match="pivot"):
        pilot.restore(wrong)
    assert pilot.decide(game, log, pilot.token(log), "ok", "discard synergy") == 121


def test_visible_block_checked_against_actual_turn():
    game, log, policy = before(1, 439)
    pilot.advance(game, log, policy)
    assert log["pending"]["step"] == 471
    block = log["blocks"][0]
    assert block["step"] == 439 and block["forecast"]["line"] == [8, 15, 9, 1, 0]
    assert pilot.brief(pilot.restore(log), log) == pilot.brief(game, log)
    for change in (
        {"agreement": False},
        {"resource_used": True},
        {"hp_lost": True},
        {"blocked": False},
    ):
        assert not pilot.clean_block(dict(block["forecast"], **change), 8, 12)
    # A fabricated claim of a clean block cannot cover an early END_TURN.
    block["forecast"]["line"] = [8, 0]
    log["actions"][440] = 0
    with pytest.raises(ValueError, match="Uncovered attack"):
        pilot.restore(log)


def test_forecast_disagreement_returns_control(monkeypatch):
    game, log, policy = before(1, 439)
    choices = iter([8, 0])

    def change():
        action = next(choices)
        return action, {
            int(a): float(a == action) for a in pilot.current(game)["mask"].nonzero()[0]
        }

    monkeypatch.setattr(policy, "suggest", change)
    pilot.advance(game, log, policy)
    assert log["pending"]["step"] == 440 and log["pending"]["proposal"] == 0
    assert log["actions"][439:] == [8]
    pilot.restore(log)


def test_cli_persists_mode_and_rejects_incompatible_cache(tmp_path, monkeypatch, capsys):
    path = tmp_path / "session.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pilot", str(path), "--new", "20", "--seed", "5", "--tactics", "--strategy", "--focus"],
    )
    pilot.main()
    first = json.loads(capsys.readouterr().out)
    assert first["reason"] == "neow"
    saved = json.loads(path.read_bytes())
    assert saved["tactics"] and saved["model_id"].endswith("/tactics-v1")
    monkeypatch.setattr(sys, "argv", ["pilot", str(path), "--reply", first["at"], "ok", "continue"])
    pilot.main()
    assert json.loads(path.read_bytes())["reviews"][0]["reason"] == "neow"
    row = recorded(1)
    row["review_rewards"] = True
    cache = tmp_path / "tactics" / f"{row['seed']}-1.json"
    pilot.save(cache, row, None)
    with pytest.raises(ValueError, match="metadata"):
        paired.play(row["seed"], 1, "tactics", tmp_path)
