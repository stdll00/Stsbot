import json
import subprocess
import sys

import pytest
from a20train import teach


def rows(path, reached, n=8):
    body = [{"index": i, "floor": 40 if i < reached else 20, "heart_killed": 0} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in body), encoding="utf8")


def course(folder, monkeypatch, fail=()):
    """A course whose steps take no time: they only write what the real ones would."""
    a = teach.parser().parse_args(["run", str(folder), "--runs", "8", "--early-files", "1"])
    a.player = "unused"
    c, done = teach.Course(a), []

    def launch(name, command, **env):
        done.append(name)
        command = [str(x) for x in command]
        code = 1 if name in fail else 0
        if name == "games" and not code:
            rows(c.games / "000000.jsonl", 3, 4)
            rows(c.games / "000004.jsonl", 3, 4)
        elif "--output" in command and not code:
            rows(teach.Path(command[command.index("--output") + 1]), 5)
        return subprocess.Popen([sys.executable, "-c", f"raise SystemExit({code})"])

    monkeypatch.setattr(c, "launch", launch)
    monkeypatch.setattr(teach.time, "sleep", lambda _: None)
    return c, done


def test_the_whole_course_and_nothing_twice(tmp_path, monkeypatch):
    c, done = course(tmp_path, monkeypatch)
    c.run()
    assert done == ["games", "early", "early", "copy", "copy", "result"]
    log = (tmp_path / "progress.log").read_text(encoding="utf8")
    assert "early copy passes" in log and "DONE" in log
    assert not list(tmp_path.glob("*.part*"))
    c, done = course(tmp_path, monkeypatch)
    c.run()
    assert done == ["games", "result"]


def test_failing_games_are_tried_again_and_then_reported(tmp_path, monkeypatch):
    c, done = course(tmp_path, monkeypatch, fail=("games",))
    with pytest.raises(SystemExit):
        c.run()
    assert done == ["games"] * 4
    assert "FAILED" in (tmp_path / "progress.log").read_text(encoding="utf8")


def test_games_go_on_when_the_card_is_busy(tmp_path, monkeypatch):
    c, done = course(tmp_path, monkeypatch, fail=("early",))
    c.run()
    assert done == ["games", "early", "early", "early", "copy", "copy", "result"]
    assert "no early check" in (tmp_path / "progress.log").read_text(encoding="utf8")


def test_a_stop_leaves_the_rest_for_later(tmp_path, monkeypatch):
    c, done = course(tmp_path, monkeypatch, fail=("copy",))
    monkeypatch.setattr(teach.time, "sleep", lambda _: "copy" in done and stop.touch())
    stop = c.games / "STOP"
    c.run()
    assert done == ["games", "early", "early", "copy"]
    assert "stopped, 2 files" in (tmp_path / "progress.log").read_text(encoding="utf8")
    c, done = course(tmp_path, monkeypatch)
    c.run()
    assert done == ["games", "copy", "copy", "result"]


def test_only_one_runs_in_a_folder(tmp_path):
    held = teach.lock(tmp_path)
    assert held and teach.lock(tmp_path) is None
    held.close()
    again = teach.lock(tmp_path)
    assert again
    again.close()
