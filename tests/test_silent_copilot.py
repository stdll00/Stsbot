"""Session persistence, review validation and JSONL recovery on the actual simulator."""

import io
import json
import sys
from copy import deepcopy

import numpy as np
import pytest

from scripts import silent_copilot as pilot


class First:
    """Always take the first legal action. Tests do not require a trained policy."""

    model_id = "first"

    def __init__(self, game):
        self.game = game

    def suggest(self):
        ids = np.flatnonzero(pilot.current(self.game)["mask"]).tolist()
        return ids[0], dict.fromkeys(ids, 1 / len(ids))


def start(automatic=False):
    log = pilot.initial(17, 222, 17, automatic)
    game = pilot.restore(log)
    pilot.advance(game, log, First(game))
    return game, log


def test_checkpoint_resume_and_review_labels():
    game, log = start()
    assert log["pending"]["reason"] == "neow"
    token = pilot.token(log)
    # Checkpoints written before static_digest was added remain readable.
    old = deepcopy(log)
    del old["static_digest"]
    resumed = pilot.restore(old)
    assert pilot.brief(resumed, old) == pilot.brief(game, log)
    for live, record in ((game, log), (resumed, old)):
        pilot.advance(live, record, First(live), (token, "ok", "採用"), follow=True)
    assert old == log
    assert pilot.counts(log)["reviewed"] == 1
    assert pilot.counts(log)["overrides"] == 0
    pilot.restore(log)
    for key, value in (
        ("action", "wrong"),
        ("suggested", "wrong"),
        ("floor", 99),
        ("turn", 5),
        ("step", 0),
        ("why", " "),
    ):
        bad = deepcopy(log)
        bad["reviews"][0][key] = value
        with pytest.raises(ValueError):
            pilot.restore(bad)
    with pytest.raises(ValueError):
        pilot.restore(dict(log, automatic_only=True))
    with pytest.raises(ValueError):
        pilot.restore(dict(log, static_digest="other"))


def test_cannot_change_proposal_behind_unchanged_label(monkeypatch):
    game, log = start()
    state = pilot.brief(game, log)
    other = next(a for a in state["legal"] if a != state["proposal"])
    bad = deepcopy(log)
    bad["pending"]["proposal"] = other
    with pytest.raises(ValueError, match="proposal"):
        pilot.restore(bad)
    monkeypatch.setattr(pilot.KeyGuard, "restrict", lambda *args: True)
    with pytest.raises(ValueError, match="proposal"):
        pilot.restore(log)
    before = deepcopy(log)
    with pytest.raises(pilot.InvalidReply, match="key"):
        pilot.advance(game, log, First(game), (state["at"], other, "why"))
    assert before == log


def test_stream_retries_only_unapplied_replies(tmp_path, monkeypatch, capsys):
    game, log = start()
    path = tmp_path / "game.json"
    pilot.save(path, log, None)
    current = pilot.brief(game, log)
    valid = {"at": current["at"], "pick": "ok", "why": "確認"}
    mistakes = ["{", "{}", "[]", "null"] + [
        json.dumps({**valid, **edit})
        for edit in (
            {"at": "stale"},
            {"pick": -1},
            {"pick": True},
            {"why": " "},
            {"why": 2},
            {"follow": "false"},
            {"folow": True},
        )
    ]
    monkeypatch.setattr(pilot, "Policy", First)
    monkeypatch.setattr(sys, "argv", ["silent_copilot", str(path), "--stream"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join([*mistakes, json.dumps(valid)])))
    pilot.main()
    first, *errors, after = map(json.loads, capsys.readouterr().out.splitlines())
    assert len(errors) == len(mistakes)
    for row in errors:
        assert row.pop("error")
        assert row == first
    assert after["reviewed"] == 1
    assert after["steps"] > first["steps"]
    saved = json.loads(path.read_bytes())
    assert saved["reviews"][0]["why"] == "確認"
    pilot.restore(saved)


def test_terminal_replay_and_stale_review():
    game, log = start(automatic=True)
    assert "outcome" in log and not log["reviews"]
    assert pilot.restore(log).result(0) == game.result(0)
    before = deepcopy(log)
    with pytest.raises(pilot.InvalidReply, match="complete"):
        pilot.advance(game, log, First(game), ("stale", "ok", "why"))
    assert log == before
    with pytest.raises(ValueError, match="result"):
        pilot.restore(dict(log, hp=-1))


def test_save_does_not_clobber_a_newer_session_or_writer_lock(tmp_path):
    path = tmp_path / "game.json"
    snapshot = pilot.save(path, {"turn": 1}, None)
    latest = pilot.save(path, {"turn": 2}, snapshot)
    with pytest.raises(ValueError, match="Another session"):
        pilot.save(path, {"turn": 3}, snapshot)
    lock = path.with_suffix(".json.lock")
    lock.touch()
    with pytest.raises(FileExistsError):
        pilot.save(path, {}, latest)
    assert lock.exists() and path.read_bytes() == latest
    assert set(tmp_path.iterdir()) == {path, lock}
