import numpy as np
import pytest

from scripts import ascension_search as search
from scripts.ascension_replay import LIVE
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def test_purge_trial_removes_a_curse_from_an_actual_silent_shop():
    row = search.controls(LIVE / "silent-a0.jsonl.gz", "silent", 0)[1]
    game = Runs(1, 2026, [int(row["game_seed"])], character="silent", ascension=0)
    counts = {"purges": 0}
    choose = search.purge_policy(counts)(game, lambda _: None)
    for action in row["actions"][:463]:
        game.step([action])
    shop = {k: v[0] for k, v in game.observe().items()}
    state = shop["scalars"].copy()
    state[3] = 34
    assert choose(dict(shop, scalars=state)) is None
    payment = choose(shop)["guide"]
    assert shop["mask"][payment]
    game.step([payment])
    selection = {k: v[0] for k, v in game.observe().items()}
    action = choose(selection)["guide"]
    assert selection["mask"][action] and VERB[action] == "SELECT_CARD"
    assert CARDS[selection["cards"][SOURCE[action], 0]] == "Decay"
    assert counts["purges"] == 1


def test_alignment_only_changes_act_four_input_below_a20():
    choose = search.align(lambda obs: obs["scalars"][1], ["act", "floor", "ascension"])
    for act, level, floor, expected in [
        (3, 0, 50, 50),
        (4, 0, 54, 55),
        (4, 19, 55, 56),
        (4, 20, 56, 56),
    ]:
        raw = np.array([act, floor, level])
        assert choose({"scalars": raw}) == expected
        assert raw[1] == floor


def test_search_budget_does_not_mutate_live_release():
    live = {"search": {"city": {"threshold": 0.9}}}
    for arm, first in [("both", 55), ("heart", 56)]:
        plan = search.variant(live, arm)["search"]
        assert plan["final"] == {"first": first, "turns": 2, "trials": 2}
        assert plan["city"] == live["search"]["city"]
    assert search.variant(live, "aligned") == live
    assert "final" not in live["search"]


def test_fork_keeps_legal_prefix_and_counts_earlier_losses(monkeypatch):
    data = search.controls(LIVE / "watcher-a0.jsonl.gz", "watcher", 0)
    row = data[0]
    earlier = next(r for r in data if r["act"] < 4)
    schema = Runs(1, 0).schema
    start = search.entry(row, 55, schema)
    assert 0 < search.entry(row, 54, schema) < start < len(row["actions"])
    releases = {"watcher": {"version": row["version"], "search": {}}}
    monkeypatch.setattr(search, "schema", schema, raising=False)
    monkeypatch.setattr(search, "directory", None, raising=False)
    monkeypatch.setattr(search, "releases", releases, raising=False)

    def same_choices(*args, prefix, start_floor, ascension):
        assert (ascension, start_floor) == (0, 55)
        assert prefix == row["actions"][:start]
        stats = {k: 0 for k in search.COUNTERS}
        stats.update(searches=10, decisions=len(row["actions"]))
        return stats, [(None, a) for a in row["actions"]]

    monkeypatch.setattr(search, "play", same_choices)
    a, b = [search.reroll((r, "heart")) for r in (row, earlier)]
    assert a["prefix_length"] == start
    assert a["suffix_counters"]["searches"] == 10
    assert b["suffix_counters"] is None
    assert "searches" not in a and "searches" not in b
    assert b["actions"] == earlier["actions"]
    report = search.paired([row, earlier], [a, b])
    assert (report["episodes"], report["rerolled"], report["changed"]) == (2, 1, 0)
    with pytest.raises(ValueError, match="mismatched"):
        search.paired([row, earlier], [b, a])


def test_paired_wins_and_losses_are_not_netted():
    a = {
        "game_seed": "1",
        "actions": [],
        "suffix_counters": {},
        "heart_start_hp": 3,
        "heart_killed": 0,
    }
    b = dict(a, game_seed="2", heart_killed=1)
    result = search.paired([a, b], [dict(a, heart_killed=1), dict(b, heart_killed=0)])
    assert result["heart_killed"] == {"control": 1, "candidate": 1, "gained": 1, "lost": 1}
