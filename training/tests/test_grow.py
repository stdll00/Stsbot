import json
import os
import subprocess
import sys

import pytest
import torch
from a20train import grow


def rows(path, floors, hearts=0):
    body = [{"index": i, "floor": f, "heart_killed": int(i < hearts)} for i, f in enumerate(floors)]
    path.write_text("".join(json.dumps(r) + "\n" for r in body), encoding="utf8")


WEAK, STRONG, BEST = [20] * 60 + [40] * 40, [20] * 40 + [40] * 60, [20] * 20 + [40] * 80


def growth(folder, monkeypatch, grades, *options):
    """The steps take no time: they only write what the real ones would."""
    start = folder / "given.pt"
    net = {"w": torch.zeros(1, dtype=torch.float16)}
    torch.save({"net": net, "ema": net, "args": {}, "decisions": 0}, start)
    a = grow.parser().parse_args(
        ["run", str(folder / "out"), "--start", str(start), "--decisions", "100", "--stage", "20"]
        + list(options)
    )
    g, done = grow.Growth(a), []

    def launch(name, command, **env):
        done.append(name)
        command = [str(x) for x in command]
        output = grow.Path(command[command.index("--output") + 1])
        if name == "train":
            output.mkdir(exist_ok=True)
            goal = int(command[command.index("--until") + 1])
            anchor = command[command.index("--anchor") + 1]
            done.append(os.path.basename(anchor))
            torch.save({"ema": net, "args": {}, "decisions": goal}, output / "last.pt")
        elif name == "starts":
            output.touch()
        else:
            rows(output, grades[done.count("grade") - 1] if name == "grade" else WEAK)
        return subprocess.Popen([sys.executable, "-c", ""])

    monkeypatch.setattr(g, "launch", launch)
    monkeypatch.setattr(grow.time, "sleep", lambda _: None)
    log = lambda: (g.dir / "progress.log").read_text(encoding="utf8")
    return g, done, log


def test_better_stages_become_the_anchor_and_two_without_a_gain_end_it(tmp_path, monkeypatch):
    g, done, log = growth(tmp_path, monkeypatch, [WEAK, STRONG, STRONG, BEST, BEST, WEAK])
    g.run()
    anchors = [x for x in done if x.endswith(".pt")]
    assert anchors == ["stage-00.pt", "stage-01.pt", "stage-01.pt", "stage-03.pt", "stage-03.pt"]
    assert done[-2:] == ["deep", "deep"]
    assert "DONE: best is stage-03.pt" in log().splitlines()[-1]
    g, done, log = growth(tmp_path, monkeypatch, [])
    g.run()  # nothing is repeated but the look-ahead command, which goes on by itself
    assert done == ["deep", "deep"]


def test_no_gain_ends_without_the_long_comparison(tmp_path, monkeypatch):
    g, done, log = growth(tmp_path, monkeypatch, [STRONG, STRONG, WEAK, BEST])
    g.run()
    assert done.count("train") == 2 and "deep" not in done
    assert "DONE: self-play did not improve" in log()


def test_it_waits_for_the_other_training(tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    g, done, log = growth(tmp_path, monkeypatch, [WEAK] * 3, "--after", str(other))
    waits = []

    def sleep(_):
        waits.append(len(done))
        text = "01-01 08:00 copy: teaching" if len(waits) < 3 else "01-01 09:00 DONE: act 3"
        (other / "progress.log").write_text(text + "\n", encoding="utf8")

    monkeypatch.setattr(grow.time, "sleep", sleep)
    g.run()
    assert waits[:3] == [0, 0, 0] and "waiting for DONE" in log()


def test_stop_and_seeds(tmp_path, monkeypatch):
    g, done, log = growth(tmp_path, monkeypatch, [WEAK] * 3, "--after", str(tmp_path / "none"))
    monkeypatch.setattr(grow.time, "sleep", lambda _: (g.games / "STOP").touch())
    g.run()
    assert not done and "stopped" in log()
    monkeypatch.setattr(sys, "argv", ["grow", "run", str(tmp_path / "x"), "--seed", "88002"])
    with pytest.raises(SystemExit):
        grow.main()
