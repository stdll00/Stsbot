import json
from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import watcher_fresh_single as single
from scripts.verify_watcher_fresh_single import change_bounds, counts, coverage, summarize
from scripts.verify_watcher_lines import records
from scripts.watcher_fresh_first import compare, nominations


def change(step=1, action=2, win=0, tail=None):
    return {"step": step, "action": action, "win": win, "tail": [] if tail is None else tail}


def test_single_change_coverage_checks_every_action_at_every_decision():
    entry = Mock()
    episode = entry.copy.return_value
    rows = [change(1, 1), change(1, 3), change(2, 0)]

    def check(alternatives):
        episode.observation.side_effect = [
            {"mask": np.array([[0, 1, 1, 1]])},
            {"mask": np.array([[1, 0, 0, 1]])},
        ]
        episode.step.side_effect = [False, True]
        coverage(entry, [2, 3], alternatives)

    check(rows)
    for altered in (rows[:-1], rows + [rows[0]], rows[:-1] + [change(2, 1)]):
        with pytest.raises(ValueError, match="alternative"):
            check(altered)


def test_single_change_reuses_only_the_identical_first_handoff():
    job = ({"seed": "5"}, [1, 3], "retrospective", {(0, 2): [7]})
    handoff = change(tail=[7])
    row = {"seed": "5", "group": "retrospective", "branches": [handoff, change(2, 0)]}
    assert single.join(job, row) == row["branches"]
    for altered in (
        [],
        [change(tail=[8])],
        [handoff, handoff],
        [handoff, change(2, 3)],
        [handoff, change(0, 1)],
        [handoff, change(3, 1)],
    ):
        with pytest.raises(ValueError):
            single.join(job, dict(row, branches=altered))
    with pytest.raises(ValueError, match="group"):
        single.join(job, dict(row, group="open"))


def test_cached_single_changes_are_bound_to_the_complete_source(tmp_path, monkeypatch):
    source = {"seed": "18446744073709551615", "baseline": [1, 2]}
    job = (source, [1, 3], "open", {})
    row = {"seed": source["seed"], "group": "open", "branches": [change()]}
    solve = Mock(return_value=row)
    monkeypatch.setattr(single, "solve", solve)
    assert single.cached((job, tmp_path)) == row
    assert single.cached((job, tmp_path)) == row
    solve.assert_called_once_with(job)
    single.cached(((dict(source, baseline=[2, 3]), *job[1:]), tmp_path))
    assert solve.call_count == 2
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_rescues_count_seeds_decisions_and_actions_separately():
    def win(turn, step, first=False):
        return {
            "turn": turn,
            "step": step,
            "action": 0 if turn == 1 else 124,
            "rank": 2,
            "samples": ["missing"] * 3,
            "first_handoff": first,
        }

    stats = counts(
        [
            {"legal": 20, "winners": [win(1, 1, True), win(1, 1), win(4, 18)]},
            {"legal": 12, "winners": [win(5, 20)]},
            {"legal": 9, "winners": []},
        ]
    )
    assert stats["legal"] == 41
    assert stats["winning_actions"] == stats["unscored"] == 4
    assert stats["by_verb"] == {"END_TURN": 2, "SELECT_CARD": 2}
    assert stats["all_losses"] == 0
    assert stats["winning_decisions"] == 3
    assert stats["rescued"] == stats["after_three"] == 2
    assert stats["first_move"] == stats["first_handoff"] == 1
    assert stats["through_three"] == stats["only_after_three"] == 1


def test_first_disagreement_uses_no_later_moves_and_accounts_for_lost_wins():
    public = {
        "continued": {"moves": [1, 2, 3], "stats": {"win": 0}},
        "wide": {"moves": [1, 4, 8, 9]},
        "spread12": {"moves": [1, 2, 3]},
        "spread24": {"moves": [1, 4, 2]},
    }
    assert nominations(public) == {"wide": (2, 4), "spread12": None, "spread24": (2, 4)}
    other = dict(public, continued={"moves": [1, 2, 3], "stats": {"win": 1}})
    battles = {"1": {"public": public}, "2": {"public": other}, "3": {"public": public}}
    losses = {"1": [change(2, 4, 1)]}
    control = {"2": [change(2, 4)]}
    report = compare(battles, {"3"}, losses, control)
    assert report["wide"] == report["spread24"]
    assert report["wide"]["changed"] == 3
    assert report["wide"]["gains"] == ["1"] and report["wide"]["losses"] == ["2"]
    assert report["spread12"]["changed"] == 0
    assert report["spread12"]["wins"] == 1
    with pytest.raises(ValueError, match="split"):
        compare(battles, {"3"}, losses, {})
    with pytest.raises(ValueError, match="nominated"):
        compare(battles, {"3"}, {"1": []}, control)


def test_an_unsuccessful_guide_fork_does_not_rule_out_a_different_single_change():
    guides = [{"seed": str(n), "attempts": [{}] * n} for n in (1, 2, 3, 16)]
    cases = [
        {"seed": "1", "group": "retrospective", "winners": [{"first_handoff": True}]},
        {"seed": "2", "group": "retrospective", "winners": []},
        {"seed": "3", "group": "retrospective", "winners": []},
        {"seed": "16", "group": "retrospective", "winners": [{"first_handoff": False}]},
        {"seed": "4", "group": "open", "winners": []},
    ]
    assert change_bounds(cases, guides) == {
        "1": [1, 1],
        "2": [2, 2],
        "3": [2, 3],
        "16": [1, 1],
    }
    with pytest.raises(ValueError, match="handoff"):
        change_bounds([dict(cases[0], winners=[]), *cases[1:]], guides)


def test_lookup_never_assigns_a_forced_death_from_failed_single_changes(monkeypatch):
    panel = ({"1": {}, "2": {}}, {}, {"1": "open", "2": "open"})
    jobs = [({"seed": s}, [9, 4, 2], "open", {}) for s in panel[0]]
    simulated = [
        {"seed": "1", "group": "open", "branches": [change(2, 1, 1, [8, 0])]},
        {"seed": "2", "group": "open", "branches": [change()]},
    ]
    monkeypatch.setattr(single, "previous", lambda root: panel)
    monkeypatch.setattr(single, "jobs", lambda root, data: jobs)
    monkeypatch.setattr(single, "read_rows", lambda path: simulated)
    _, wins, status = single.lookup()
    assert status == {"1": "win", "2": "open"}
    assert wins == {"1": {"step-2-1": [9, 1, 8, 0]}}


def test_saved_single_changes_cover_the_frozen_losses_and_rebuild_every_winning_path():
    root = single.PLAN.parent
    report = json.loads((root / "single.json").read_text(encoding="utf8"))
    cases = report["cases"]
    assert report == summarize(cases, root)
    assert len(report["changes"]) == 126
    assert Counter(b[0] for b in report["changes"].values()) == {1: 39, 2: 87}
    assert report["total"]["first_handoff"] == 8
    rows = records(root / "single.jsonl.gz")
    _, wins, states = single.lookup(root)
    assert Counter(states.values()) == {"win": 161, "death": 12, "open": 199}
    for job, case, row in zip(single.jobs(root), cases, rows.values(), strict=True):
        seed = case["seed"]
        assert seed == row["seed"] == job[0]["seed"]
        assert case["group"] == row["group"] == job[2]
        assert case["legal"] == len(row["branches"])
        branches = [b for b in row["branches"] if b["win"]]
        saved = {k: v for k, v in wins.get(seed, {}).items() if k.startswith("step-")}
        assert len(branches) == len(saved)
        for b, w in zip(branches, case["winners"], strict=True):
            assert all(b[k] == w[k] for k in ("step", "action", "turn", "prior", "alternative"))
            step, action = b["step"], b["action"]
            path = saved[f"step-{step}-{action}"]
            assert path == job[1][: step - 1] + [action] + b["tail"]
            assert w["steps"] == len(path) and w["hp"] > 0
            assert w["first_handoff"] == ((step - 1, action) in job[3])
    assert report["total"]["legal"] == 40504
    assert report["total"]["winning_actions"] == 651
    assert report["total"]["rescued"] == 57


def test_first_disagreement_includes_the_original_wins_and_only_nominated_controls():
    root = single.PLAN.parent
    first = json.loads((root / "first.json").read_text(encoding="utf8"))
    controls = first["controls"]
    battles = records(root / "battles.jsonl.gz")
    _, _, states = single.previous(root)
    forced = {s for s, status in states.items() if status == "death"}
    rows = records(root / "single.jsonl.gz")
    losses = {s: row["branches"] for s, row in rows.items()}
    assert len(controls) == 15 and sum(map(len, controls.values())) == 32
    for seed, branches in controls.items():
        choices = nominations(battles[seed]["public"])
        assert [(b["step"], b["action"]) for b in branches] == sorted(
            set(choices.values()) - {None}
        )
    assert compare(battles, forced, losses, controls) == first["comparison"]
    assert {k: v["wins"] for k, v in first["comparison"].items()} == {
        "wide": 13,
        "spread12": 14,
        "spread24": 16,
    }


def test_later_wins_need_multiple_changes_and_keep_the_original_split():
    from scripts.watcher_witness import include_fresh_search

    root = single.PLAN.parent
    report = json.loads((root / "single.json").read_text(encoding="utf8"))
    cases = {c["seed"]: c for c in report["cases"]}
    panel = single.lookup(root)
    for stage in ("late", "revisit", "midturn"):
        panel = include_fresh_search(panel, root, stage)
        later = records(root / f"handoff-{stage}.jsonl.gz")
        assert later
        for seed, row in later.items():
            assert cases[seed]["group"] == "open" and not cases[seed]["winners"]
            assert len(row["attempts"]) > 1
            assert set(panel[1][seed]) == {stage}
        group = json.loads((root / f"{stage}.json").read_text(encoding="utf8"))["groups"]["all"]
        assert Counter(panel[2].values()) == {k: group[k] for k in ("win", "death", "open")}
    late_only = [
        s
        for s, case in cases.items()
        if case["winners"] and min(w["turn"] for w in case["winners"]) > 3
    ]
    assert late_only == ["16418718387598451480"]
    assert panel[1][late_only[0]]["step-27-124"][26] == 124
