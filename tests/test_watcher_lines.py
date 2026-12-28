import json
from collections import Counter

import numpy as np
import pytest
import torch

from scripts import verify_watcher_midturn as midcheck
from scripts import watcher_lines as study
from scripts import watcher_midturn as midturn
from scripts import watcher_midturn_cap as midcap
from scripts.seed_audit import read_rows
from scripts.verify_watcher_bounds import certify, check_attempts
from scripts.verify_watcher_coverage import MODES, original_stats
from scripts.verify_watcher_forks import summarize, validate, verify_case
from scripts.verify_watcher_frontier import check_attempts as check_frontier
from scripts.verify_watcher_frontier import check_short
from scripts.verify_watcher_handoff import summarize as summarize_handoffs
from scripts.verify_watcher_handoff import verify_case as verify_handoff
from scripts.verify_watcher_late import band, check_tails, search_counts
from scripts.verify_watcher_late import check_one as check_late
from scripts.verify_watcher_lines import DATA, paired, records, replay
from scripts.verify_watcher_revisit import check_paths, check_tree
from scripts.verify_watcher_revisit import verify as verify_revisit
from scripts.watcher_archive import primary as primary_cases
from scripts.watcher_coverage import planner
from scripts.watcher_exhaust import explore, select
from scripts.watcher_forks import diagnose
from scripts.watcher_fresh import PLAN
from scripts.watcher_frontier import CLOSING, RESTARTS, Frontier, close_fight, remaining, restart
from scripts.watcher_hand_value import HandRank
from scripts.watcher_hand_value import jobs as hand_jobs
from scripts.watcher_hand_value import verify as verify_hand
from scripts.watcher_handoff import STAGES, jobs
from scripts.watcher_interventions import frontier_cases, one_move
from scripts.watcher_late import checkpoints
from scripts.watcher_late import jobs as late_jobs
from scripts.watcher_misses import forks, losses
from scripts.watcher_paths import PROFILES, AlternateLines
from scripts.watcher_proofs import budget, check, estimate, pending, schedule
from scripts.watcher_proofs import summarize as summarize_trees
from scripts.watcher_recorded_lines import RecordedLines
from scripts.watcher_revisit import TREE_BUDGET
from scripts.watcher_revisit import jobs as revisit_jobs
from scripts.watcher_revisit import solve as revisit
from scripts.watcher_witness import (
    bounds_catalog,
    catalog,
    closing_catalog,
    enumerated_catalog,
    frontier_catalog,
    hand_catalog,
    initial_catalog,
    late_catalog,
    midturn_catalog,
    restart_catalog,
    revisit_catalog,
    statuses,
)
from stsbot.a20.heart_beam import CoveredBeam
from stsbot.a20.spear import DEATH, _review_end

SEED = "8580896726076867358"


def load_report(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def test_group_forks_by_step_and_action():
    prior = [1, 4, 5]
    paths = {"a": [1, 2], "b": [1, 2, 6], "c": [1, 3], "d": [1, 4, 2]}
    assert forks(prior, paths) == {(1, 2): ["a", "b"], (1, 3): ["c"], (2, 2): ["d"]}
    with pytest.raises(ValueError, match="terminal"):
        forks(prior, {"a": [1, 4]})


def test_complete_death_tree_requires_every_legal_branch(entry):
    seed = "4183925888820745298"
    ((panel, source, budget),) = select(209, [seed])
    assert (panel, source["seed"], budget) == ("primary", seed, 209)
    with pytest.raises(ValueError, match="Duplicate"):
        select(209, [seed, seed])
    with pytest.raises(ValueError, match="Missing"):
        select(209, ["unknown"])
    ep = study.entrance(source)
    game = study.game
    result = explore(game, ep, budget=208)
    assert (result["status"], result["reason"]) == ("open", "budget")
    assert game.env.pool_live == 0
    result = explore(game, ep, budget=209)
    assert result == {"status": "death", "actions": [], "nodes": 209, "leaves": 159, "depth": 6}
    assert game.env.pool_live == 0
    certify(ep, result, study.s["obs_overflow"])
    with pytest.raises(ValueError, match="More legal"):
        certify(ep, dict(result, nodes=208), study.s["obs_overflow"])
    assert estimate(ep, seed, width=512) == (result["nodes"], result["depth"])
    assert game.env.pool_live == 0
    info = check((source, dict(result, hp=2)), details=True)
    assert sum(g["deaths"] for g in info["by_last_decision"].values()) == result["leaves"]


def test_alternate_search_preserves_the_top_half_and_different_hands():
    scores = np.array([10, 8, 7, 6, 4, 3, 2])
    keys = np.column_stack((np.arange(7), [0, 0, 0, 1, 0, 1, 2]))
    assert AlternateLines.distinct(scores, keys, 4).tolist() == [0, 1, 3, 6]
    assert AlternateLines.distinct(scores, keys[:, 0], 4).tolist() == [0, 1, 2, 3]
    first = next(iter(PROFILES))
    with pytest.raises(ValueError, match="Incomplete"):
        check_attempts({"attempts": [[first, 22, 2]], "actions": []})


def test_win_loss_and_unresolved_entrances_are_disjoint():
    trees = records(DATA / "trees.jsonl.gz")
    paths = records(DATA / "paths.jsonl.gz")
    initial = set(initial_catalog())
    assert initial.isdisjoint(trees)
    assert len(trees) + len(initial) == 676
    assert paths.keys() == {s for s, r in trees.items() if r["status"] == "open"}
    wins = set(bounds_catalog())
    forced = {s for s, r in trees.items() if r["status"] == "death"}
    undecided = {s for s, r in paths.items() if not r["actions"]}
    assert wins | forced | undecided == initial | trees.keys()
    report = load_report("bounds.json")
    counts = report["groups"]["all"]
    assert counts["wins"] == len(wins)
    assert counts["open"] == len(undecided)
    assert counts["death"] == len(forced)
    assert len(wins) + len(forced) + len(undecided) == 676
    frontier = records(DATA / "frontier.jsonl.gz")
    assert frontier.keys() == undecided
    additions = {s for s, r in frontier.items() if r["actions"]}
    assert set(frontier_catalog()) == wins | additions
    report = load_report("frontier.json")
    assert set(report["new"]) == additions
    assert report["groups"]["all"]["wins"] == len(wins) + len(additions)
    assert report["groups"]["all"]["open"] == len(undecided - additions)
    assert report["groups"]["all"]["death"] == len(forced)
    assert report["short"] == check_short(DATA, trees)
    assert len(report["short"]["seeds"]) == 14
    restarts = records(DATA / "restarts.jsonl.gz")
    assert restarts.keys() == undecided - additions
    latest = {s for s, r in restarts.items() if r["actions"]}
    assert set(restart_catalog()) == wins | additions | latest
    report = load_report("restarts.json")
    assert set(report["new"]) == latest
    assert sum(r["wins"] for r in report["by_prior_turn"].values()) == len(latest)
    assert report["groups"]["all"]["wins"] == len(restart_catalog())
    assert report["groups"]["all"]["open"] == len(restarts) - len(latest)
    closing = records(DATA / "closing.jsonl.gz")
    assert closing.keys() == {
        s
        for s, row in restarts.items()
        if not row["actions"] and max(row["prior_turn"], max(t for _, t in row["attempts"])) >= 5
    }
    extra = {s for s, r in closing.items() if r["actions"]}
    report = load_report("closing.json")
    assert len(closing) == 143 and set(report["new"]) == extra
    last = closing_catalog()
    assert set(last) == wins | additions | latest | extra
    assert report["groups"]["all"]["wins"] == len(last)
    assert report["groups"]["all"]["open"] == len(restarts) - len(latest) - len(extra)
    selected = records(DATA / "enumerated.jsonl.gz")
    final = late_catalog()
    states = statuses(final, include_revisit=False)
    deaths = {s for s, row in selected.items() if row["status"] == "death"}
    assert {s for s, status in states.items() if status == "death"} == forced | deaths
    assert {
        s for s, status in states.items() if status == "open"
    } == restarts.keys() - final.keys() - deaths
    assert {s for s, status in states.items() if status == "win"} == set(final)


def test_size_probes_only_prioritize_unresolved_fights_and_do_not_certify_them(entry):
    jobs = pending()
    probes = records(DATA / "size-probes.jsonl.gz")
    rows = records(DATA / "enumerated.jsonl.gz")
    assert budget(1) == budget(2**20) == 2**21
    assert budget(2**20 + 1) == 2**22
    assert budget(2**22) == 2**23
    assert budget(2**22 + 1) == 0
    with pytest.raises(ValueError, match="positive"):
        budget(0)
    with pytest.raises(ValueError, match="Missing size"):
        list(schedule(jobs, {}))
    with pytest.raises(ValueError, match="Incorrect set"):
        summarize_trees(jobs, probes, {})
    report = summarize_trees(jobs, probes, rows)
    assert report == load_report("enumerated.json")
    seed = min(probes, key=lambda s: probes[s]["estimate"])
    assert estimate(study.entrance(jobs[seed][1]), seed) == (
        probes[seed]["estimate"],
        probes[seed]["probe_depth"],
    )
    assert check((jobs[seed][1], rows[seed])) == seed
    damaged = dict(rows[seed], status="open")
    with pytest.raises(ValueError, match="Inconsistent"):
        summarize_trees(jobs, probes, {**rows, seed: damaged})
    statuses_found = statuses(enumerated_catalog(), include_revisit=False)
    assert all(statuses_found[s] == rows[s]["status"] for s in rows)
    assert all(statuses_found[s] == "open" for s in jobs.keys() - rows.keys())


def test_hand_ranking_accounts_for_current_cost_block_and_ignored_cards(entry):
    rank = HandRank(study.game, 1, 3)
    cards = np.zeros((5, 10, 15), dtype=np.int16)
    cards[:, 0, 0] = rank.wallop
    cards[:, 0, 1] = [1, 1, 1, 1, 2]
    cards[:, 0, 6] = [0, 2, 3, -2, 0]
    cards[:, 0, 8] = 12
    options, left = rank.options(cards, np.full(5, 2), np.full(5, 20))
    assert options[0] > options[1] > options[2] > 0
    assert options[3] == options[4] == 0
    assert left.tolist() == [8, 8, 20, 20, 20]


def test_hand_search_only_uses_the_remaining_open_fights(entry):
    states = statuses(enumerated_catalog(), include_revisit=False)
    assert {r["seed"] for _, _, r in hand_jobs()} == {
        s for s, status in states.items() if status == "open"
    }
    result = verify_hand(DATA)
    assert result == load_report("hand-value.json")
    assert set(result["new"]) == hand_catalog().keys() - enumerated_catalog().keys()
    assert len(hand_catalog()) == result["groups"]["all"]["wins"]
    assert result["groups"]["all"]["death"] == list(states.values()).count("death")


def test_frontier_can_keep_a_defensive_line_and_requires_all_missed_passes(entry):
    beam = Frontier(study.game)
    scores = np.array([10, 9, 8, 7, 6])
    keys = np.zeros((5, 9), dtype=np.int64)
    keys[:, 0] = np.arange(5)
    keys[:, 1] = [1, 1, 1, 2, 3]
    keys[:, 2] = [1, 1, 1, 50, 1]
    assert beam.distinct(scores, keys, 2).tolist() == [0, 3]
    assert beam.distinct(scores, keys, 6).tolist() == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="Unfinished"):
        check_frontier({"attempts": [[250, 2]], "actions": []})


def test_frontier_reproduces_a_newly_confirmed_win(entry):
    seed = "1800265415598321838"
    source = next(row for row in primary_cases() if row["seed"] == seed)
    ep = study.entrance(source)
    study.restore(study.game, ep)
    beam = Frontier(study.game)
    moves = beam.finish(turns=20)
    assert moves == catalog()[seed]["frontier"]
    assert not beam.invalid and not study.game.env.pool_live
    assert replay(study.game, ep, moves, "frontier")[0] == 1


def test_restart_stream_and_turn_are_reproducible(entry):
    seed = "11394459635064267458"
    job = next(job for job in remaining() if job[2]["seed"] == seed)
    expected = records(DATA / "restarts.jsonl.gz")[seed]
    assert job[0] == expected["prior_turn"] == 13
    assert restart(job) == expected
    assert check_frontier(expected, RESTARTS) == 1
    with pytest.raises(ValueError, match="Unfinished"):
        check_frontier(dict(expected, actions=[]), RESTARTS)


def test_handoff_covers_all_new_witnesses_once():
    report = load_report("handoff.json")
    cases = report["cases"]
    assert report["groups"]["all"] == summarize_handoffs(cases)
    covered = {r["seed"] for r in cases}
    assert len(covered) == len(cases)
    assert covered == set(catalog()) - initial_catalog().keys()
    for stage in STAGES:
        rows = records(DATA / f"handoff-{stage}.jsonl.gz")
        matching = [r for r in cases if r["seed"] in rows]
        assert len(matching) == len(rows)
        assert report["groups"][stage] == summarize_handoffs(matching)


def test_late_selection_covers_every_previously_open_entrance_once():
    for fresh, size in ((False, 390), (True, 199)):
        root = DATA.parent / "watcher-fresh" if fresh else DATA
        selected = list(late_jobs(fresh))
        rows = records(root / "late.jsonl.gz")
        assert len(selected) == size
        assert [source["seed"] for _, _, source in selected] == list(rows)
        assert all(rows[src["seed"]]["prior_turn"] == last for last, _, src in selected)
        report = json.loads((root / "late.json").read_text(encoding="utf8"))
        assert report["search"]["starts"] == size
        assert report["new"] == [s for s, row in rows.items() if row["actions"]]
        totals = Counter()
        by_turn = {key: Counter() for key in ("1-3", "4-7", "8+")}
        for row in rows.values():
            counts = search_counts(row)
            totals.update(counts)
            by_turn[band(row["prior_turn"])].update(counts)
        assert by_turn == report["prior_turn"]
        assert by_turn["8+"]["starts"] == (19 if fresh else 40)
        assert totals == report["search"]
        if fresh:
            from scripts.watcher_fresh_remaining import lookup
            from scripts.watcher_witness import include_fresh_search

            panel = lookup()
            assert rows.keys() == {s for s, state in panel[2].items() if state == "open"}
            _, wins, states = include_fresh_search(panel, root, "late")
            assert len(wins) == report["groups"]["all"]["win"]
        else:
            prior = statuses(hand_catalog(), include_revisit=False)
            assert rows.keys() == {s for s, state in prior.items() if state == "open"}
            wins = late_catalog()
            states = statuses(wins, include_revisit=False)
            assert len(wins) == report["groups"]["all"]["wins"]
        assert sum(v == "open" for v in states.values()) == report["groups"]["all"]["open"]
        for s, record in rows.items():
            if record["actions"]:
                assert wins[s]["late"] == record["actions"]
            else:
                assert states[s] == "open"


def test_a_closed_turn_eleven_prefix_can_still_be_won_by_revisiting_turn_nine(entry):
    seed = "2653884454521102898"
    job = next(j for j in late_jobs() if j[2]["seed"] == seed)
    row = records(DATA / "late.jsonl.gz")[seed]
    assert check_late(job, row) == 32
    assert row["tails"][0]["status"] == "death"
    assert row["tails"][0]["leaves"] == 736
    root = study.entrance(job[2])
    turns = checkpoints(root, row["checkpoint"], 25)
    assert max(turns) == 11
    assert row["actions"][:23] == turns[9][1]
    assert row["actions"][:24] != row["checkpoint"][:24]
    with pytest.raises(ValueError, match="prefix"):
        check_tails(turns, row["tails"], [0, *row["actions"][1:]])
    with pytest.raises(ValueError, match="Heart HP"):
        checkpoints(root, row["checkpoint"], 24)
    with pytest.raises(ValueError, match="suffix"):
        check_tails(turns, row["tails"][:-1], row["actions"])
    study.restore(study.game, turns[9][0])
    beam = RecordedLines(study.game)
    with pytest.raises(ValueError, match="requested turn"):
        beam.finish(first_turn=8)
    assert not study.game.env.pool_live


@pytest.mark.parametrize("fresh", [False, True])
def test_revisit_checks_every_saved_near_miss_and_the_next_tree_size_band(fresh):
    root = PLAN.parent if fresh else DATA
    previous = records(root / "late.jsonl.gz")
    probes = records(root / ("remaining.jsonl.gz" if fresh else "size-probes.jsonl.gz"))
    rows = records(root / "revisit.jsonl.gz")
    near = {s for s, r in previous.items() if r["checkpoint"] and not r["actions"]}
    trees = {
        s
        for s, r in previous.items()
        if not r["actions"] and 2**22 < probes[s]["estimate"] <= 2**23
    }
    assert not near.intersection(trees)
    assert rows.keys() == {s for s, r in previous.items() if not r["actions"]}
    assert {s for s, r in rows.items() if "status" in r} == trees
    report = verify_revisit(root, fresh, certify=False)
    assert report == json.loads((root / "revisit.json").read_text(encoding="utf8"))
    assert report["near"]["starts"] == len(near)
    assert report["openings"]["starts"] == len(rows.keys() - near - trees)
    if fresh:
        from scripts.watcher_fresh_remaining import lookup
        from scripts.watcher_witness import include_fresh_search

        prior = include_fresh_search(lookup(), root, "late")
        _, wins, states = include_fresh_search(prior, root, "revisit")
    else:
        wins = revisit_catalog()
        states = statuses(wins)
    group = report["groups"]["all"]
    assert len(wins) == group["win" if fresh else "wins"]
    for label in ("death", "open"):
        assert sum(v == label for v in states.values()) == group[label]
    assert report["forced"] == [s for s in rows if states[s] == "death"]
    assert report["new"] == [s for s in rows if states[s] == "win"]
    for s in report["new"]:
        assert wins[s]["revisit"] == rows[s]["actions"]


def test_revisit_restarts_from_saved_paths_and_tracks_improvements(entry):
    root = PLAN.parent
    rows = records(root / "revisit.jsonl.gz")
    selected = {src["seed"]: (p, src, info) for p, src, info in revisit_jobs(True)}
    seed = "12360148931271895416"
    _, src, info = selected[seed]
    row = rows[seed]
    assert info["low"] == 19 and info["initial"] == 128
    ep = study.entrance(src)
    assert check_paths(ep, row, info) == "win"
    with pytest.raises(ValueError, match="restart"):
        check_paths(ep, dict(row, attempts=[dict(row["attempts"][0], turn=5)]), info)
    damaged = [dict(a) for a in row["attempts"]]
    del damaged[1]["improvement"]
    with pytest.raises(ValueError, match="improvement"):
        check_paths(ep, dict(row, attempts=damaged), info)
    with pytest.raises(ValueError, match="prefix"):
        check_paths(ep, dict(row, actions=[-1, *row["actions"][1:]]), info)
    direct = "12195522303013252472"
    assert revisit(selected[direct]) == rows[direct]
    assert not study.game.env.pool_live


def test_revisit_rejects_budget_exhaustion_and_inaccurate_terminal_counts():
    rows = records(DATA / "revisit.jsonl.gz")
    budgeted = next(r for r in rows.values() if r.get("status") == "open")
    assert budgeted["reason"] == "budget" and budgeted["budget"] == TREE_BUDGET
    with pytest.raises(ValueError, match="Inconsistent"):
        check_tree(None, dict(budgeted, status="death"), budgeted, budgeted["hp"], False)
    closed = next(r for r in rows.values() if r.get("status") == "death")
    with pytest.raises(ValueError, match="terminal deaths"):
        check_tree(None, dict(closed, leaves=closed["leaves"] - 1), closed, closed["hp"], False)


def test_revisit_from_scratch_requires_three_trials_and_a_real_checkpoint_to_continue():
    info = {"initial": 420, "low": 420, "path": []}
    step = {"turn": 1, "stats": [1024, 3, 301]}
    row = {"attempts": [step] * 3, "prior_hp": 420, "actions": []}
    assert check_paths(None, row, info) == "open"
    with pytest.raises(ValueError, match="Incomplete"):
        check_paths(None, dict(row, attempts=[step] * 2), info)
    with pytest.raises(ValueError, match="No checkpoint"):
        check_paths(None, dict(row, attempts=[step] * 4), info)
    better = {"turn": 1, "stats": [4000, 5, 300]}
    with pytest.raises(ValueError, match="improvement"):
        check_paths(None, dict(row, attempts=[step, step, better]), info)


def test_winning_opening_can_stop_without_a_prior_checkpoint(entry):
    seed = "16499960474704348799"
    _, source, info = next(job for job in revisit_jobs() if job[1]["seed"] == seed)
    row = records(DATA / "revisit.jsonl.gz")[seed]
    assert info["low"] == 400 and not info["path"]
    assert len(row["attempts"]) == 1 and row["attempts"][0]["turn"] == 1
    assert len(row["actions"]) == 59
    assert check_paths(study.entrance(source), row, info) == "win"
    with pytest.raises(ValueError, match="improvement"):
        check_paths(None, dict(row, actions=[]), info)


@pytest.mark.parametrize("fresh", [False, True])
def test_midturn_covers_only_unresolved_entrances_with_a_saved_path(fresh):
    root = PLAN.parent if fresh else DATA
    earlier = records(root / "late.jsonl.gz")
    last = records(root / "revisit.jsonl.gz")
    expected = {
        seed
        for seed, row in last.items()
        if "status" not in row
        and not row["actions"]
        and (earlier[seed]["checkpoint"] or any("improvement" in a for a in row["attempts"]))
    }
    rows = records(root / "midturn.jsonl.gz")
    assert rows.keys() == expected
    report = midcheck.verify(root, fresh, enumerate_deaths=False)
    assert report == json.loads((root / "midturn.json").read_text(encoding="utf8"))
    assert report["total"]["starts"] == len(expected)
    assert report["new"] == [s for s, row in rows.items() if row["actions"]]
    previous = json.loads((root / "revisit.json").read_text(encoding="utf8"))["groups"]["all"]
    current = report["groups"]["all"]
    assert current["open"] == previous["open"] - len(report["new"])
    assert current["death"] == previous["death"]
    if fresh:
        from scripts.watcher_fresh_remaining import lookup
        from scripts.watcher_witness import include_fresh_search

        panel = lookup()
        for method in ("late", "revisit", "midturn"):
            panel = include_fresh_search(panel, root, method)
        assert len(panel[1]) == current["win"]
        assert all(panel[2][s] == ("win" if r["actions"] else "open") for s, r in rows.items())
    else:
        assert len(midturn_catalog()) == current["wins"]


def test_midturn_backtrack_counts_the_continuation_only_once(monkeypatch):
    calls = []

    def siblings(state, skip, budget):
        calls.append((state, skip, budget))
        if state == 2:
            return {"nodes": 5, "leaves": 3, "depth": 2, "status": "death", "actions": []}
        if state == 1:
            return {"nodes": 0, "leaves": 0, "depth": 0, "status": "death", "actions": []}
        return {"status": "win", "actions": [8], "nodes": 1, "leaves": 0, "depth": 1}

    monkeypatch.setattr(midturn, "alternatives", siblings)
    closed, edge = midturn.backtrack([0, 1, 2], [4, 9])
    cap = midturn.BUDGET
    assert calls == [(2, None, cap), (1, 9, cap - 6), (0, 4, cap - 7)]
    assert closed == {
        "prefix": 1,
        "nodes": 6,
        "leaves": 3,
        "depth": 3,
        "status": "death",
        "actions": [],
    }
    assert midcheck.check_tree(None, [4, 9], closed, edge, enumerate_deaths=False) == 0
    midcheck.check_attempts(None, [4, 9], edge, [], [8])
    with pytest.raises(ValueError, match="enumerated win"):
        midcheck.check_attempts(None, [4, 9], edge, [], [4])


def test_midturn_does_not_promote_a_losing_suffix_to_a_forced_entrance(entry):
    seed = "2722274416287761097"
    job = next(j for j in midturn.jobs() if j[1]["seed"] == seed)
    row = records(DATA / "midturn.jsonl.gz")[seed]
    assert len(row["path"]) == 71 and row["low"] == 16
    assert row["closed"]["prefix"] == 64 and row["closed"]["leaves"] == 237
    assert midcheck.check(job, row) == 67
    assert statuses(midturn_catalog())[seed] == "open"
    with pytest.raises(ValueError, match="losing prefix"):
        midcheck.check(job, dict(row, closed=dict(row["closed"], prefix=0)))
    with pytest.raises(ValueError, match="Incomplete branch"):
        midcheck.check(job, dict(row, attempts=row["attempts"][:-1]), enumerate_deaths=False)


def test_midturn_winning_branch_must_leave_at_the_recorded_decision(entry):
    seed = "9998767533158044302"
    job = next(j for j in midturn.jobs(True) if j[1]["seed"] == seed)
    row = records(PLAN.parent / "midturn.jsonl.gz")[seed]
    assert row["closed"]["prefix"] == 50
    assert row["attempts"][-1][:2] == [27, 4]
    assert row["actions"][:27] == row["path"][:27]
    assert row["actions"][27] != row["path"][27]
    with pytest.raises(ValueError, match="winning fork"):
        midcheck.check(job, dict(row, actions=row["path"]), enumerate_deaths=False)


def test_damage_target_probe_preserves_the_unsolved_cases_and_uses_their_observed_caps(entry):
    selected = list(midcap.selected())
    rows = json.loads((DATA / "midturn-cap.json").read_text(encoding="utf8"))
    assert len(selected) == len(rows) == 21
    assert Counter(r["limit"] for r in rows) == {200: 18, 197: 3}
    improved = 0
    for job, row in zip(selected, rows, strict=True):
        panel, source, info, updates, low = job
        assert (row["seed"], row["panel"]) == (source["seed"], panel)
        assert low <= 100 and not row["actions"]
        _, states = midturn.rebuild(study.entrance(source), info, updates, low)
        turns, limit, goal, pivot = midcap.quota_starts(states)
        assert (limit, goal, pivot) == (row["limit"], row["goal"], row["pivot"])
        for profile, trial in zip(midcap.ATTEMPTS, row["attempts"], strict=True):
            turn = max(1, pivot - profile[0])
            assert trial[:2] == [turns[turn][0], turn]
            assert trial[2] > 0 and turn <= trial[3] <= 20
        improved += min(a[4] for a in row["attempts"]) < low
    assert improved == 6


def test_broader_search_reproduces_a_turn_five_or_later_win(entry):
    seed = "3555401392246420938"
    job = next(j for j in remaining(closing=True) if j[2]["seed"] == seed)
    expected = records(DATA / "closing.jsonl.gz")[seed]
    assert job[0] >= 5 and check_frontier(expected, CLOSING) == 1
    assert close_fight(job) == expected


def test_handoff_checks_first_disagreement_and_recomputes_public_policy(entry):
    seed = "2424818338178304339"
    job = next(j for j in jobs("bounds") if j[1]["seed"] == seed)
    row = records(DATA / "handoff-bounds.jsonl.gz")[seed]
    case = verify_handoff(job, row, recompute=True)
    assert (case["corrections"], case["last_turn"]) == (2, 1)
    with pytest.raises(ValueError, match="disagreement"):
        verify_handoff(job, dict(row, attempts=[dict(row["attempts"][0], step=2)]))
    with pytest.raises(ValueError, match="first winning handoff"):
        verify_handoff(job, dict(row, attempts=row["attempts"][:1]))


def test_all_single_overrides_of_frontier_losses_have_replayable_tails(entry):
    rows = list(read_rows(DATA / "frontier-interventions.jsonl.gz"))
    cases = {r["seed"]: r for r in frontier_cases(DATA)}
    assert set(cases) == set(load_report("frontier.json")["new"])
    report = load_report("frontier-diagnosis.json")
    assert report["legal"] == len(rows) == 4364
    assert all(isinstance(r["tail"], list) for r in rows)
    won = [r for r in rows if r["win"]]
    assert len(won) == report["wins"]
    assert len({r["seed"] for r in won}) == report["rescued"]
    wins = catalog()
    for row in won:
        played = cases[row["seed"]]["played"]
        key = f"step-{row['step']}-{row['action']}"
        moves = [*played[: row["step"] - 1], row["action"], *row["tail"]]
        assert wins[row["seed"]][key] == moves
    sample = won[0]
    case = cases[sample["seed"]]
    ep = study.entrance(case["source"])
    validate(ep, case["played"], sample, True)
    with pytest.raises(ValueError, match="Wrong intervention outcome"):
        validate(ep, case["played"], dict(sample, win=0), False)


def test_coverage_preserves_each_world_without_displacing_shared_paths(entry):
    beam = CoveredBeam(study.game)
    beam.width = beam.carry_width = 1
    samples = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([9, 8, 7, 6, 7, 7])
    keys = np.array([1, 2, 1, 3, 4, 4])
    actions = np.array([0, 1, 1, 0, 1, 0])
    args = samples, scores, keys, actions
    assert beam._prune(*args, carry=False).tolist() == [0, 1]
    assert beam._prune(*args, carry=True).tolist() == [0, 1, 2, 5]
    beam.within_turn = True
    assert beam._prune(*args, carry=False).tolist() == [0, 1, 2, 5]


def test_single_override_and_missing_branch(entry):
    seed = "6976835985045142377"
    case = next(row for row in losses(study.game.schema) if row["seed"] == seed)
    (observed,) = diagnose(case)
    assert observed["shared"]["status"] == ["missing"] * 3
    assert observed["isolated"]["status"] == ["live"] * 3
    ep = study.entrance(case["source"])
    win = one_move(ep, case["played"], 0, 121)
    assert win["win"] == 1 and win["alternative"] == "Apotheosis"
    assert [121, *win["tail"]] == catalog()[seed]["step-1-121"]
    assert study.game.env.pool_live == 0
    with pytest.raises(ValueError, match="Incomplete"):
        verify_case((case, [], False))


def test_diagnosis_and_coverage_are_distinct_from_policy_results():
    branches = load_report("forks.json")
    d = load_report("diagnosis.json")
    assert summarize(d["cases"], branches) == d
    assert (d["forks"], d["rescued"], d["wins"], d["legal"]) == (15, 13, 123, 2144)
    assert d["shared"]["samples"] == {"live": 12, "missing": 26, "loss_only": 7}
    before = records(DATA / "continued.jsonl.gz") | records(DATA / "repeat.jsonl.gz")
    primary = records(DATA / "rows.jsonl.gz")
    control = {s for s, r in before.items() if r["stats"]["continued"]["win"]}
    report = load_report("coverage.json")["all"]
    assert report["reference_nodes"] == sum(
        original_stats(primary, r, s)[1] for s, r in before.items()
    )
    for name in MODES:
        variant = records(DATA / (name + ".jsonl.gz"))
        assert variant.keys() == before.keys()
        winners = {s for s, r in variant.items() if r["stats"]["win"]}
        assert paired(control, winners).items() <= report[name].items()
    prior = {r["seed"] for panel in load_report("report.json").values() for r in panel["examples"]}
    assert set(initial_catalog()) == prior | set(report["new"])
    assert len(prior) == 53 and report["any"] == 108


@pytest.fixture
def entry(monkeypatch):
    threads = torch.get_num_threads()
    for module, keys in (
        (study.heart, ("model", "encoder")),
        (study, ("game", "pulse", "s", "enemy_hp")),
    ):
        for key in keys:
            monkeypatch.setattr(module, key, None, raising=False)
    try:
        study.setup()
        source = next(row for row in primary_cases() if row["seed"] == SEED)
        yield study.entrance(source)
    finally:
        torch.set_num_threads(threads)


def test_pulse_end_review_needs_a_safe_improvement_in_both_samples():
    actions = np.array([0, 1, 8, 9])
    values = np.array([[50, 25], [79, 200], [80, 55], [200, 20]])
    assert _review_end(actions, 0, values) == 8
    values[2, 1] -= 1
    assert _review_end(actions, 0, values) == 0
    values[0, 1] = values[1:, 1] = DEATH
    assert _review_end(actions, 0, values) == 0


def test_matching_replays_and_separate_counts():
    primary = records(DATA / "rows.jsonl.gz")
    continued = records(DATA / "continued.jsonl.gz")
    second = records(DATA / "repeat.jsonl.gz")
    extended = records(DATA / "extended.jsonl.gz")
    assert len(primary) == 408 and len(second) == 268
    assert primary.keys() == continued.keys() == extended.keys()
    assert primary.keys().isdisjoint(second)
    summary = json.loads((DATA / "report.json").read_text(encoding="utf8"))
    for panel, rows in (("primary", primary), ("repeat", second)):
        wins = {
            key: {s for s, r in rows.items() if r["stats"][key]["win"]}
            for key in ("control", "policy")
        }
        assert summary[panel]["relative_to_control"]["policy"] == paired(
            wins["control"], wins["policy"]
        )
        late = continued if panel == "primary" else second
        wins["continued"] = {s for s, r in late.items() if r["stats"]["continued"]["win"]}
        assert len(wins["continued"]) == 14
        assert summary[panel]["continued_vs_policy"] == paired(wins["policy"], wins["continued"])
        if panel == "primary":
            witnessed = {s for s, r in primary.items() if r["stats"]["best"]["win"]}
            assert wins["control"] | wins["policy"] <= witnessed
            assert len(witnessed) == 25
            assert len(witnessed | {s for s, r in extended.items() if r["actions"]}) == 33


def test_no_hidden_state_in_public_search(monkeypatch, entry):
    ep = entry
    expected = records(DATA / "rows.jsonl.gz")[SEED]
    game = study.game
    env = game.env

    class Guard:
        def pool_roots(self, slots, det_seeds, strict):
            assert det_seeds is not None
            assert len(set(det_seeds)) == len(slots)
            return env.pool_roots(slots, det_seeds, strict=strict)

        def __getattr__(self, key):
            return getattr(env, key)

    monkeypatch.setattr(game, "env", Guard())
    # Rebind pulse so that its simulations use the same guard.
    monkeypatch.setattr(study, "pulse", study.pulse_policy(game))

    def no_recorded(*args):
        pytest.fail("offline branch used in a live decision")

    monkeypatch.setattr(RecordedLines, "trace", no_recorded)
    monkeypatch.setattr(RecordedLines, "finish", no_recorded)
    moves, result = study.play(ep, public=True)
    assert moves == expected["policy"]
    assert (result["win"], result["end_turn"], result["end_hp"]) == (1, 7, 9)
    assert env.pool_live == 0
    assert replay(game, ep, moves, "public", result)[0] == 1
    moves, result = study.play(ep, public=True, later=True)
    assert moves == records(DATA / "continued.jsonl.gz")[SEED]["continued"]
    assert env.pool_live == 0
    replay(game, ep, moves, "continued", result)
    for name in ("spread12", "spread24"):
        row = records(PLAN.parent / (name + ".jsonl.gz"))[SEED]
        moves, result = study.play(ep, public=True, later=True, planner=planner(name))
        assert moves == row["moves"] and result["nodes"] == row["stats"]["nodes"]
        assert env.pool_live == 0
        replay(game, ep, moves, name, row["stats"])
    with pytest.raises(ValueError, match="illegal action"):
        replay(game, ep, [-1], "invalid")


def test_offline_witness_is_replayable_and_leaves_live_state_alone(entry):
    ep = entry
    study.restore(study.game, ep)
    before = {k: v.copy() for k, v in study.game.observe().items()}
    beam = RecordedLines(study.game)
    witness = beam.finish()
    assert witness == records(DATA / "extended.jsonl.gz")[SEED]["actions"]
    assert study.game.env.pool_live == 0
    for k, v in study.game.observe().items():
        np.testing.assert_array_equal(v, before[k])
    assert replay(study.game, ep, witness, "offline")[0] == 1
