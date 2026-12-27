import gzip
import json
from collections import Counter

import numpy as np
import pytest

from scripts.verify_watcher_fresh import METHODS, summarize
from scripts.watcher_fresh import seeds_for
from scripts.watcher_fresh_battles import PUBLIC, cohort, load_plan
from stsbot.a20.environment import Runs
from stsbot.a20.heart_beam import SpreadBeam, spread_order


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
    with pytest.raises(ValueError, match="terminal floor"):
        check(first, dict(second, floor=57))
    with pytest.raises(ValueError, match="terminal floor"):
        check(first, dict(second, outcome="VICTORY"))
    with pytest.raises(ValueError):
        check(first)
    with pytest.raises(ValueError, match="out-of-order"):
        check(second, first)
    with pytest.raises(ValueError, match="membership"):
        check(dict(first, outcome="VICTORY"), second)
    with pytest.raises(ValueError, match="Different Heart"):
        check(first, dict(second, seed=str(seeds[0])))
    with pytest.raises(ValueError, match="Different Heart"):
        check(first, dict(second, baseline=[]))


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
