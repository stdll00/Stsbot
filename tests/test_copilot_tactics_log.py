"""Reproduce checkpoints from the paired A20H evaluation."""

import gzip
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from sts_env import replay_episodes

from scripts import eval_copilot_tactics as paired
from scripts import silent_copilot as pilot
from scripts.silent_copilot_turns import compare
from stsbot.a20.environment import config_for
from stsbot.a20.review import restore as load_snapshot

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
    line = block["forecast"]["line"]
    # Windows and Linux may rank equivalent copies of Defend differently.
    assert block["step"] == 439 and line == log["actions"][439:444]
    assert line[0] == block["proposal"] and line[-1] == 0
    assert pilot.clean_block(block["forecast"], line[0], 12)
    assert pilot.brief(pilot.restore(log), log) == pilot.brief(game, log)
    for change in (
        {"agreement": False},
        {"resource_used": True},
        {"hp_lost": True},
        {"blocked": False},
    ):
        assert not pilot.clean_block(dict(block["forecast"], **change), line[0], 12)
    # A fabricated claim of a clean block cannot cover an early END_TURN.
    block["forecast"]["line"] = [line[0], 0]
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


def test_replay_manual_and_one_choice_branches():
    """Check archived alternatives on the same engine state, without inference."""
    with gzip.open(DATA / "branches.json.gz", "rt", encoding="utf8") as f:
        data = json.load(f)
    with gzip.open(DATA / "tactics.jsonl.gz", "rt", encoding="utf8") as f:
        rows = {r["index"]: r for r in map(json.loads, f)}

    manual = data["manual"]
    base = rows[202]
    assert manual["actions"][:1219] == base["actions"][:1219]
    assert pilot.restore(manual).result(0)["outcome"] == "DEATH"
    game = pilot.Runs(1, 2026, character="silent", ascension=20)

    def snapshot(row, step):
        actions = row["actions"]
        states, _ = replay_episodes(
            config_for("silent", ascension=20),
            [int(row["game_seed"])],
            actions,
            [0, len(actions)],
            [step],
            num_threads=1,
        )
        return states[0]

    def finish(line):
        for i, action in enumerate(line):
            assert pilot.apply(game, action) == (i == len(line) - 1)
        return game.result(0)

    options = {(b["step"], b["action"]): b for b in data["single"]}
    assert len(options) == len(data["single"]) == 184
    for step in range(1219, len(base["actions"])):
        saved = snapshot(base, step)
        load_snapshot(game, saved)
        for a in np.flatnonzero(pilot.current(game)["mask"]):
            if a == base["actions"][step]:
                continue
            branch = options.pop((step, a))
            assert branch["line"][0] == a
            load_snapshot(game, saved)
            assert finish(branch["line"])["outcome"] == "DEATH"
    assert not options

    passes = {
        (row["index"], t["step"]): t["pivot"]["wave7"]
        for row in rows.values()
        for t in row["reviews"]
        if "pivot" in t and t["choice"] != t["pivot"]["wave7"]
    }
    assert len(passes) == len(data["skip"]) == 33
    differences = Counter()
    for branch in data["skip"]:
        i, step = branch["index"], branch["step"]
        assert passes.pop((i, step)) == branch["skip_line"][0] == 240
        load_snapshot(game, snapshot(rows[i], step))
        end = finish(branch["skip_line"])
        assert end["floor"] == branch["skip_floor"] and rows[i]["floor"] == branch["pick_floor"]
        differences[np.sign(branch["pick_floor"] - branch["skip_floor"])] += 1
    assert differences == {1: 5, 0: 21, -1: 7}
