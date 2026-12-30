"""Replay real A20H decisions through the deck-aware Silent copilot."""

import gzip
import json
import sys
from copy import deepcopy

import pytest

from scripts import silent_copilot as pilot


@pytest.fixture
def boss_offer():
    # Freeze the path up to the first boss reward. Only the next proposal changes.
    with gzip.open(
        "experiments/silent-strategy/tactics/tactics.jsonl.gz", "rt", encoding="utf8"
    ) as f:
        row = next(r for r in map(json.loads, f) if r["index"] == 14)
    log = dict(
        pilot.initial(20, row["seed"], 14, focus=True, review_rewards=True, deck=True),
        strategy=True,
        tactics=True,
    )
    game = pilot.restore(log)
    log["actions"] = row["actions"][:185]
    log["forced"] = [i for i in row["forced"] if i < 185]
    for key in ("reviews", "blocks", "finishes"):
        log[key] = [item for item in row.get(key, []) if item["step"] < 185]
    for a in log["actions"]:
        assert not pilot.apply(game, a)
    assert pilot.Policy(game, tactics=True).suggest()[0] == row["actions"][185] == 240
    pilot.advance(game, log, pilot.Policy(game, tactics=True, deck=True))
    return log


def test_deck_offer_survives_resume_and_manual_override(boss_offer, tmp_path, monkeypatch, capsys):
    log = boss_offer
    assert log["model_id"].endswith("/tactics-v1/deck-v1")
    prompt = pilot.brief(pilot.restore(log), log)
    assert prompt["reason"] == "boss_card" and prompt["step"] == 185
    assert prompt["deck_changes"] == 1
    (edit,) = log["deck_edits"]
    assert edit == prompt["deck_edit"]
    assert edit["prior"] == 240 and edit["from"] == "SKIP"
    assert edit["proposal"] == prompt["proposal"] == 122
    assert edit["to"] == "Venomology" and edit["gain"] > 0 and edit["offers"] == 47
    path = tmp_path / "run.json"
    pilot.save(path, log, None)
    why = "Keep the deck small"
    monkeypatch.setattr(sys, "argv", ["pilot", str(path), "--reply", prompt["at"], "240", why])
    pilot.main()
    assert json.loads(capsys.readouterr().out)["reason"] == "boss_relic"
    saved = json.loads(path.read_bytes())
    review = saved["reviews"][-1]
    assert review["deck_edit"] == edit and review["why"] == why
    assert review["choice"] == saved["actions"][185] == 240
    game = pilot.restore(saved)
    with pytest.raises(pilot.InvalidReply, match="Stale"):
        pilot.decide(game, saved, prompt["at"], "ok", why)


def test_deck_edits_checked_against_offer_and_checkpoint(boss_offer):
    log = boss_offer
    with pytest.raises(ValueError, match="deck mode"):
        pilot.restore(dict(log, model_id=log["model_id"].removesuffix("/deck-v1")))
    with pytest.raises(ValueError, match="Deck edit checkpoint"):
        pilot.restore(dict(log, deck_edits=[]))
    wrong = deepcopy(log)
    wrong["deck_edits"][0]["gain"] = wrong["pending"]["deck_edit"]["gain"] = 10
    assert pilot.token(wrong) != pilot.token(log)
    with pytest.raises(ValueError, match="Invalid deck edit"):
        pilot.restore(wrong)


def test_deck_cli_a20_only_and_automatic_replay(tmp_path, monkeypatch, capsys):
    path = tmp_path / "auto.json"
    args = [
        "pilot",
        str(path),
        "--new",
        "19",
        "--deck",
        "--auto",
        "--seed",
        "943273",
        "--index",
        "1150",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        pilot.main()
    assert error.value.code == 2 and "--deck requires --new 20" in capsys.readouterr().err
    assert not path.exists()
    args[3] = "20"
    pilot.main()
    result = json.loads(capsys.readouterr().out)
    assert result["deck_changes"] >= 1 and result["reviewed"] == 0
    log = json.loads(path.read_bytes())
    edit = log["deck_edits"][0]
    assert edit["reason"] == "early_damage" and edit["to"] == "Dagger Spray"
    assert log["actions"][edit["step"]] == edit["proposal"]
    assert pilot.restore(log).result(0)["illegal_actions"] == 0
    edit["prior"] = edit["proposal"]
    with pytest.raises(ValueError, match="Invalid deck edit"):
        pilot.restore(log)
