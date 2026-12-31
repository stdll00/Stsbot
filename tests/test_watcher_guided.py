import json

import numpy as np
import pytest

from scripts import verify_watcher_guided as audit
from scripts import watcher_guided as guided
from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_forks import summarize, verify_case
from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_fresh import PLAN
from scripts.watcher_interventions import handoff_cases
from scripts.watcher_misses import first_difference
from scripts.watcher_tracking import frames, hand_codes
from scripts.watcher_witness import guided_catalog, include_fresh_search, midturn_catalog, statuses


@pytest.mark.parametrize("fresh, count", [(False, 62), (True, 40)])
def test_only_the_unsolved_midturn_paths_are_guided(fresh, count):
    root = PLAN.parent if fresh else DATA
    prior = records(root / "midturn.jsonl.gz")
    rows = records(root / "guided.jsonl.gz")
    assert len(rows) == count
    assert rows.keys() == {key for key, row in prior.items() if not row["actions"]}
    summary = audit.verify(root, fresh)
    assert summary == json.loads((root / "guided.json").read_text(encoding="utf8"))
    wins = {key for key, row in rows.items() if row["actions"]}
    assert {r["seed"] for r in summary["new"]} == wins
    before = json.loads((root / "midturn.json").read_text(encoding="utf8"))["groups"]["all"]
    after = summary["groups"]["all"]
    assert before["open"] - after["open"] == len(wins)
    assert before["death"] == after["death"]
    if fresh:
        from scripts.watcher_fresh_remaining import lookup

        panel = lookup()
        for method in ("late", "revisit", "midturn", "guided"):
            panel = include_fresh_search(panel, root, method)
        assert len(panel[1]) == after["win"]
        assert all(panel[2][seed] == ("win" if seed in wins else "open") for seed in rows)
    else:
        assert len(guided_catalog()) == after["wins"]
        assert guided_catalog().keys() - midturn_catalog().keys() == wins


@pytest.fixture(scope="module")
def examples():
    study.setup()
    return {j[1]["seed"]: j for j in guided.jobs()}, records(DATA / "guided.jsonl.gz")


def test_guided_win_leaves_the_proven_loss_early_and_survives_an_extra_turn(examples):
    jobs, rows = examples
    key = "2722274416287761097"
    job, row = jobs[key], rows[key]
    assert job[-1] == 16 and len(job[2]) == 71
    assert statuses(midturn_catalog())[key] == "open"
    assert statuses(guided_catalog())[key] == "win"
    assert row["actions"] == guided_catalog()[key]["guided"]
    assert first_difference(job[2], row["actions"]) == 21
    assert len(row["actions"]) == 75
    assert audit.check(job, row)[0] == 67
    assert study.game.result(0)["hp"] == 1
    assert row["rounds"][0]["attempts"][-1][4] == 7
    assert not study.game.env.pool_live
    with pytest.raises(ValueError, match="Incomplete guided search"):
        audit.check(job, dict(row, actions=[]))
    with pytest.raises(ValueError, match="prefix"):
        audit.suffix(job, row, 1)
    wrong = [a.copy() for a in row["rounds"][0]["attempts"]]
    wrong[-1][4] += 1
    with pytest.raises(ValueError, match="terminal action on turn"):
        audit.check(job, dict(row, rounds=[dict(row["rounds"][0], attempts=wrong)]))


def test_only_the_suffix_of_the_improved_path_is_proven_dead():
    root = PLAN.parent
    key = "14589368970886146974"
    with pytest.raises(ValueError, match="Select a seed"):
        audit.verify(root, True, after=34)
    result = audit.verify(root, True, seed=key, after=34)
    assert result["after"] == 34 and result["turn"] == 8
    assert (result["hp"], result["heart"], result["capacity"]) == (1, 206, 200)
    assert result["suffix"] == {
        "status": "death",
        "actions": [],
        "nodes": 1407,
        "leaves": 970,
        "depth": 7,
    }
    assert "status" not in result
    assert not study.game.env.pool_live
    job = next(j for j in guided.jobs(True) if j[1]["seed"] == key)
    row = records(root / "guided.jsonl.gz")[key]
    for length in (0, 39):
        with pytest.raises(ValueError, match="prefix"):
            audit.suffix(job, row, length)


def test_retry_replays_the_improved_guide_and_preserves_its_prefix(examples):
    jobs, rows = examples
    key = "3587742702504429697"
    job, row = jobs[key], rows[key]
    first, retry = row["rounds"]
    assert job[-1] == 39 and first["improved"] == 15
    assert retry["attempts"][0][:3] == [6, 7, 44]
    assert row["actions"][:44] == first["nearest"][:44]
    assert first_difference(first["nearest"], row["actions"]) == 50
    assert audit.check(job, row)[1] == 15
    with pytest.raises(ValueError, match="retry cohort"):
        audit.check(job, dict(row, rounds=[first], actions=[]))
    with pytest.raises(ValueError, match="improvement"):
        audit.check(job, dict(row, rounds=[dict(first, improved=14), retry]))
    altered = [-1, *row["actions"][1:]]
    with pytest.raises(ValueError, match="prefix"):
        audit.check(job, dict(row, actions=altered))
    with pytest.raises(ValueError, match="schedule"):
        audit.check(job, dict(row, rounds=[first, first]))


def test_fresh_win_tracks_the_improved_line_after_two_turns():
    study.setup()
    key = "14027835137544328969"
    job = next(j for j in guided.jobs(True) if j[1]["seed"] == key)
    row = records(PLAN.parent / "guided.jsonl.gz")[key]
    singles = next(r for r in read_rows(PLAN.parent / "single.jsonl.gz") if r["seed"] == key)
    assert len(singles["branches"]) == 201
    assert not any(branch["win"] for branch in singles["branches"])
    closed = records(PLAN.parent / "midturn.jsonl.gz")[key]["closed"]
    assert closed["prefix"] == 32 and closed["leaves"] == 7948
    first, second, third = row["rounds"]
    assert job[-1] == 41 and second["improved"] == 21 and third["improved"] == 18
    assert third["attempts"][-1][:3] == [18, 3, 13]
    assert first_difference(second["nearest"], row["actions"]) == 13
    assert len(row["actions"]) == 49
    assert audit.check(job, row) == (45, 18)
    assert study.game.result(0)["hp"] == 1
    with pytest.raises(ValueError, match="retry cohort"):
        audit.check(job, dict(row, rounds=[first, second], actions=[]))
    states = guided.path_states(study.entrance(job[1]), second["nearest"], 21)
    guide = frames(study.game, states)
    assert sum(map(len, guide.values())) == len(states)
    assert (guide[3][0].scalars[4], guide[3][0].boss) == (16, 602)
    assert not study.game.env.pool_live


def test_hand_codes_include_upgrades_and_current_cost_but_ignore_other_piles():
    cards = np.zeros((1, 10, 15), dtype=np.int16)
    cards[0, :, 0] = 99
    cards[0, :4, 1] = 1
    cards[0, 1, 4] = 1
    cards[0, 2, 6] = 2
    codes = hand_codes({"cards": cards})[0]
    assert codes[0] == codes[3]
    assert len(set(codes[:3])) == 3
    assert not codes[4:].any()


def test_reference_weights_depend_on_cards_actually_played(examples):
    jobs, _ = examples
    _, source, path, low = jobs["2722274416287761097"]
    states = guided.path_states(study.entrance(source), path, low)
    guide = guided.reference(study.game, path, states)
    assert guide.goal == 6
    assert guide.turns[2][0] == 21
    assert guide.boss[2] == 641 and guide.hp[2] == 65
    assert guide.weights[2, guided.V["card"].index("WheelKick")] >= 1.5
    assert sum(len(group) for group in guide.worlds.values()) == len(path) + 1
    assert not study.game.env.pool_live
    with pytest.raises(ValueError, match="Incomplete guide"):
        guided.reference(study.game, path[:-1], states)


@pytest.mark.parametrize("stage", ["guided", "resources", "resources-wide"])
def test_all_changes_to_the_original_losses_have_terminal_replays(stage):
    study.setup()
    rows = records(DATA / f"{stage}.jsonl.gz")
    inputs = list(handoff_cases(DATA, stage))
    by_seed = {key: [] for key, row in rows.items() if row["actions"]}
    assert {case["seed"] for case in inputs} == by_seed.keys()
    for record in read_rows(DATA / f"{stage}-interventions.jsonl.gz"):
        by_seed[record["seed"]].append(record)
    cases, branches = [], []
    for case in inputs:
        data = by_seed[case["seed"]]
        result, traces = verify_case((case, data, False))
        cases.append(result)
        branches.extend(traces)
    actual = {**summarize(cases, branches), "branches": branches}
    expected = json.loads((DATA / f"{stage}-diagnosis.json").read_text(encoding="utf8"))
    assert actual == expected
    with pytest.raises(ValueError, match="Incomplete"):
        verify_case((inputs[0], by_seed[inputs[0]["seed"]][1:], False))
