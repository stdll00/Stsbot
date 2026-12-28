import gzip
import json
from collections import Counter

import numpy as np
import pytest

from scripts.seed_audit import read_rows
from scripts.verify_watcher_fresh import DATA, METHODS, summarize
from scripts.verify_watcher_handoff import summarize as summarize_handoffs
from scripts.watcher_fresh import block_tag, save, seeds_for
from scripts.watcher_fresh_battles import PUBLIC, cohort, load_plan, score_blocks
from scripts.watcher_fresh_followup import lookup, unresolved, validate
from scripts.watcher_fresh_handoff import jobs as handoffs
from scripts.watcher_fresh_handoff import selected
from scripts.watcher_fresh_remaining import classify
from scripts.watcher_fresh_remaining import lookup as final_lookup
from scripts.watcher_fresh_remaining import summarize as final_summary
from stsbot.a20.environment import Runs
from stsbot.a20.heart_beam import SpreadBeam, spread_order


def test_all_fresh_entrances_have_exactly_one_matched_comparison():
    plan = load_plan()
    report = json.loads((DATA / "report.json").read_text(encoding="utf8"))
    arrivals = list(cohort(DATA / "runs.jsonl.gz", plan))
    results = read_rows(DATA / "battles.jsonl.gz")
    wins = {k: set() for k in METHODS}
    offline = Counter()
    nodes = Counter()
    open_seeds = []
    for row, battle in zip(arrivals, results, strict=True):
        key = row["seed"]
        assert (row["index"], key) == (battle["index"], battle["seed"])
        assert set(battle["public"]) == set(PUBLIC)
        if row["outcome"] == "VICTORY":
            wins["keyed"].add(key)
        for name, policy in battle["public"].items():
            nodes[name] += policy["stats"]["nodes"]
            if policy["stats"]["win"]:
                wins[name].add(key)
        extra = battle["offline"]
        if any(key in group for group in wins.values()):
            assert extra is None
            offline["solved"] += 1
        elif extra["status"] == "win":
            assert extra["actions"]
            offline["trees" if "tree" in extra else extra["attempts"][-1][0]] += 1
        else:
            assert extra["status"] in ("death", "open") and not extra["actions"]
            offline[extra["status"]] += 1
            if extra["status"] == "open":
                open_seeds.append(key)
    assert report["public_nodes"] == nodes
    for name, value in summarize(wins, offline, plan, len(arrivals)).items():
        assert report[name] == value
    extra = json.loads((DATA / "followup.json").read_text(encoding="utf8"))
    followup = list(read_rows(DATA / "followup.jsonl.gz"))
    assert [r["seed"] for r in followup] == open_seeds
    solved = {r["seed"] for r in followup if validate(r)}
    assert solved == {r["seed"] for r in extra["examples"]}
    assert extra["verified_wins"] == report["verified_wins"] + len(solved)
    assert extra["unresolved"] == len(open_seeds) - len(solved)
    assert extra["forced_deaths"] == report["forced_deaths"]
    entries, paths, states = lookup()
    assert list(entries) == [row["seed"] for row in arrivals]
    assert Counter(states.values()) == Counter(
        win=extra["verified_wins"], death=extra["forced_deaths"], open=extra["unresolved"]
    )
    for name, seeds in wins.items():
        assert {s for s, methods in paths.items() if name in methods} == seeds
    for row in followup:
        method = validate(row)
        if method:
            assert paths[row["seed"]] == {method: row["actions"]}
        else:
            assert states[row["seed"]] == "open"


def test_later_checks_only_cover_remaining_entrances():
    entries, prior_wins, prior_states = lookup()
    sources, wins, states = final_lookup()
    assert entries == sources
    rows = {r["seed"]: r for r in read_rows(DATA / "remaining.jsonl.gz")}
    assert rows.keys() == {s for s, status in prior_states.items() if status == "open"}
    assert all(paths == wins[seed] for seed, paths in prior_wins.items())
    assert all(prior_states[s] == states[s] for s in prior_states.keys() - rows.keys())
    report = json.loads((DATA / "remaining.json").read_text(encoding="utf8"))
    assert final_summary(DATA, entries, wins, states, rows) == report
    assert set(report["new"]) == {s for s in rows if states[s] != "open"}
    assert set(wins) == {s for s, value in states.items() if value == "win"}
    corrections = json.loads((DATA / "handoff.json").read_text(encoding="utf8"))
    assert corrections["summary"] == summarize_handoffs(corrections["cases"])
    missed = set(wins) - {s for s, methods in wins.items() if methods.keys() & set(METHODS)}
    guides = handoffs(DATA, (sources, wins, states))
    attempts = read_rows(DATA / "handoff.jsonl.gz")
    for job, row, case in zip(guides, attempts, corrections["cases"], strict=True):
        seed = job[1]["seed"]
        missed.remove(seed)
        assert row["seed"] == case["seed"] == seed
        assert row["guide"] == job[2]
        assert len(row["attempts"]) == case["corrections"]
        assert row["attempts"][-1]["turn"] == case["last_turn"]
    assert not missed


@pytest.mark.parametrize("stage", ["late", "revisit", "midturn"])
def test_later_handoffs_are_separate_from_the_original_missed_wins(stage):
    prior = {r["seed"] for r in read_rows(DATA / "handoff.jsonl.gz")}
    if stage in ("revisit", "midturn"):
        prior.update(r["seed"] for r in read_rows(DATA / "handoff-late.jsonl.gz"))
    if stage == "midturn":
        prior.update(r["seed"] for r in read_rows(DATA / "handoff-revisit.jsonl.gz"))
    wins = json.loads((DATA / f"{stage}.json").read_text(encoding="utf8"))["new"]
    report = json.loads((DATA / f"handoff-{stage}.json").read_text(encoding="utf8"))
    assert report["summary"] == summarize_handoffs(report["cases"])
    assert wins and not prior.intersection(wins)
    assert [c["seed"] for c in report["cases"]] == wins
    rows = read_rows(DATA / f"handoff-{stage}.jsonl.gz")
    for job, row, case in zip(selected(DATA, stage), rows, report["cases"], strict=True):
        assert row["seed"] == job[1]["seed"] == case["seed"]
        assert row["guide"] == job[2] == stage
        assert len(row["attempts"]) == case["corrections"]
        assert row["attempts"][-1]["turn"] == case["last_turn"]


def test_probe_without_full_enumeration_is_never_a_loss():
    source = {"index": 7, "seed": "123"}
    hand = {"attempts": [[120, 3]] * 3, "actions": []}
    skipped = dict(source, panel="fresh", probe_depth=13, estimate=10**8, tree=None, hand=hand)
    assert classify(source, skipped) == "open"
    with pytest.raises(ValueError, match="Missing hand"):
        classify(source, dict(skipped, hand=None))
    with pytest.raises(ValueError, match="full tree selection"):
        classify(source, dict(skipped, estimate=100000))
    tree = {
        "seed": "123",
        "panel": "fresh",
        "budget": 2**21,
        "nodes": 99000,
        "leaves": 66000,
        "actions": [],
        "status": "death",
    }
    solved = dict(skipped, estimate=100000, tree=tree, hand=None)
    assert classify(source, solved) == "death"
    with pytest.raises(ValueError, match="Unnecessary hand"):
        classify(source, dict(solved, hand=hand))
    with pytest.raises(ValueError, match="Inconsistent"):
        classify(source, dict(solved, tree=dict(tree, reason="budget")))
    with pytest.raises(ValueError, match="Different remaining"):
        classify(source, dict(skipped, index=8))


def test_followup_excludes_prior_wins_and_deaths_and_requires_all_eligible_passes():
    sources = [{"index": i, "seed": str(i), "outcome": "DEATH"} for i in range(4)]
    battles = [
        dict(row, public={}, offline=extra)
        for row, extra in zip(
            sources,
            [None, {"status": "win"}, {"status": "death"}, {"status": "open", "actions": []}],
            strict=True,
        )
    ]
    assert list(unresolved(sources, battles)) == sources[3:]
    with pytest.raises(ValueError, match="Different comparison"):
        list(unresolved(sources, reversed(battles)))
    with pytest.raises(ValueError, match="labeled open"):
        list(unresolved([dict(sources[3], outcome="VICTORY")], battles[3:]))
    attempts = {"frontier": [[10, 3]] * 3, "restarts": [[7, 4]] * 8}
    row = {"actions": [], "attempts": attempts}
    assert validate(row) is None
    attempts["frontier"][0] = [10, 5]
    with pytest.raises(ValueError, match="Missing follow-up"):
        validate(row)
    attempts["closing"] = [[11, 6]]
    with pytest.raises(ValueError, match="Unfinished"):
        validate(row)
    assert validate(dict(row, actions=[3])) == "closing"


def test_panel_rejects_missing_or_selected_starts(tmp_path):
    plan = dict(load_plan(), n=2)
    seeds = seeds_for(plan)
    first = {"index": 0, "floor": 55, "outcome": "DEATH", "steps": 2}
    second = dict(first, index=1, seed=str(seeds[1]), floor=56, baseline=[0, 2])
    path = tmp_path / "runs.jsonl.gz"

    def check(*rows):
        with gzip.open(path, "wt") as f:
            for r in rows:
                print(json.dumps(r), file=f)
        return list(cohort(path, plan))

    assert check(first, second) == [second]
    win = dict(second, floor=57, outcome="VICTORY")
    assert check(first, win) == [win]
    act3 = dict(first, floor=52, outcome="VICTORY", act3=[1, 4])
    assert check(act3, win) == [win]
    with pytest.raises(ValueError, match="Act III"):
        check(dict(act3, act3=[]), win)
    with pytest.raises(ValueError, match="terminal floor"):
        check(first, dict(second, floor=57))
    with pytest.raises(ValueError, match="terminal floor"):
        check(first, dict(second, outcome="VICTORY"))
    with pytest.raises(ValueError):
        check(first)
    with pytest.raises(ValueError, match="out-of-order"):
        check(second, first)
    with pytest.raises(ValueError, match="terminal floor"):
        check(dict(first, outcome="VICTORY"), second)
    with pytest.raises(ValueError, match="Different Heart"):
        check(first, dict(second, seed=str(seeds[0])))
    with pytest.raises(ValueError, match="Different Heart"):
        check(first, dict(second, baseline=[]))


def test_scoring_resumes_without_repeating_a_block_or_publishing_partial_data(tmp_path):
    plan = dict(load_plan(), n=2, block=1)
    tag = block_tag(plan, plan["device"])
    blocks = tmp_path / ("blocks-" + tag)
    blocks.mkdir()
    calls = []

    class Pool:
        def map(self, fn, rows):
            for row in rows:
                calls.append(row["index"])
                yield {"index": row["index"], "seed": row["seed"]}

    rows = [
        {"index": i, "seed": str(s), "floor": 56, "outcome": "DEATH", "steps": 1, "baseline": [1]}
        for i, s in enumerate(seeds_for(plan))
    ]
    save(rows[:1], blocks / "000000.jsonl.gz")
    final = tmp_path / "battles.jsonl.gz"
    score_blocks(tmp_path, plan, Pool())
    assert calls == [0] and not final.exists()
    save(rows[1:], blocks / "000001.jsonl.gz")
    score_blocks(tmp_path, plan, Pool())
    assert calls == [0, 1] and not final.exists()
    save(rows, tmp_path / "runs.jsonl.gz")
    score_blocks(tmp_path, plan, Pool())
    assert calls == [0, 1] and [r["index"] for r in read_rows(final)] == [0, 1]
    saved = final.read_bytes()

    def select_second(sources, results):
        for source, result in zip(sources, results, strict=True):
            if result["index"] == 1:
                yield source

    score_blocks(tmp_path, plan, Pool(), followup=(select_second, dict))
    assert calls == [0, 1, 1] and final.read_bytes() == saved
    assert [r["index"] for r in read_rows(tmp_path / "followup.jsonl.gz")] == [1]
    save([{"index": 1, "seed": "wrong"}], tmp_path / ("battles-" + tag) / "000001.jsonl.gz")
    with pytest.raises(ValueError, match="Mismatched"):
        score_blocks(tmp_path, plan, Pool())


def test_matched_wins_keep_the_full_denominator_and_separate_witnesses():
    wins = {k: set() for k in METHODS}
    wins["continued"] = {"a", "b"}
    wins["wide"] = {"b", "c", "d"}
    wins["spread12"] = {"d"}
    plan = dict(load_plan(), n=100)
    counts = Counter(solved=4, open=2, expanded=1, death=1)
    out = summarize(wins, counts, plan, 8)
    assert (out["starts"], out["heart_entrances"]) == (100, 8)
    assert out["wins_across_public_methods"] == 4 and out["verified_wins"] == 5
    assert out["forced_deaths"] == 1 and out["unresolved"] == 2
    pair = out["wide_vs_continued"]
    assert (pair["gained"], pair["lost"]) == (2, 1)
    secondary = out["secondary_vs_continued"]["spread12"]
    assert (secondary["gained"], secondary["lost"]) == (1, 2)
    assert (pair["neow_delta_pp"], pair["heart_delta_pp"]) == (1, 12.5)
    assert pair["neow_delta_ci95_pp"][1] < pair["heart_delta_ci95_pp"][1]
    with pytest.raises(ValueError):
        summarize(wins, counts, plan, 9)
    with pytest.raises(ValueError):
        summarize(wins, Counter(solved=3, open=2, expanded=1, death=1), plan, 8)


def test_spread_slots_are_assigned_within_each_world_and_ties_are_stable():
    beam = SpreadBeam(Runs(1, 1, character="watcher"), 12)
    size = 8
    sample = np.repeat([0, 2], size)
    scores = np.repeat([20, 10], size)
    keys = np.column_stack((np.tile(np.arange(size), 2), np.tile([1, 1, 1, 1, 1, 2, 3, 4], 2)))
    actions = np.arange(len(sample))
    assert spread_order(scores[:size], keys[:size], 6).tolist() == [0, 1, 2, 5, 6, 7]
    chosen = beam._prune(sample, scores, keys, actions, carry=True)
    assert chosen.tolist() == [0, 1, 2, 5, 6, 7, 8, 9, 10, 13, 14, 15]
    assert beam._prune(sample, scores, keys, actions, carry=False).tolist() == actions.tolist()
    assert PUBLIC == ("continued", "wide", "spread12", "spread24")
