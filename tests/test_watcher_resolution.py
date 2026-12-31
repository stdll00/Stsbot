import json
from collections import Counter
from unittest.mock import Mock

import pytest

from scripts import verify_watcher_resolution as audit
from scripts import watcher_resolution as search
from scripts.verify_watcher_lines import records
from scripts.watcher_witness import resolution_panel


def example():
    job = ("fresh", {"seed": "170", "baseline": [0]}, 0)
    probe = {
        "panel": "fresh",
        "seed": "170",
        "probes": [[120, 4], [2**25, 9], [200, 8]],
        "median": 200,
        "previous_budget": 0,
    }
    tree = {
        "seed": "170",
        "panel": "fresh",
        "budget": 2**23,
        "hp": 7,
        "status": "death",
        "actions": [],
        "depth": 5,
        "nodes": 220,
        "leaves": 108,
    }
    return job, probe, tree


def test_budget_uses_all_three_probes_and_doubles_the_previous_limit():
    job, probe, tree = example()
    assert search.budget(probe) == 2**23
    assert search.budget(dict(probe, median=2**22 + 1)) == 2**24
    assert search.budget(dict(probe, previous_budget=2**23)) == 2**24
    assert search.budget(dict(probe, median=search.LIMIT)) == 2 * search.LIMIT
    assert not search.budget(dict(probe, median=search.LIMIT + 1))
    for size in (0, -3, True, 0.5):
        with pytest.raises(ValueError, match="size"):
            search.budget(dict(probe, median=size))
    for bad in (dict(probe, median=120), dict(probe, probes=probe["probes"][:2])):
        with pytest.raises(ValueError, match="repeated estimate"):
            search.validate(job, dict(bad, tree=tree))
    with pytest.raises(ValueError, match="larger trees"):
        search.validate(job, dict(probe, tree=None))
    high = dict(probe, median=2**25, probes=[[2**25, 15]] * 3)
    assert search.validate(job, dict(high, tree=None)) == "skipped"
    with pytest.raises(ValueError, match="larger trees"):
        search.validate(job, dict(high, tree=tree))


def test_rejects_wrong_entrance_and_incomplete_or_budget_limited_deaths():
    job, probe, tree = example()
    with pytest.raises(ValueError, match="entrance"):
        search.validate(job, dict(probe, previous_budget=32768, tree=tree))
    with pytest.raises(ValueError, match="incomplete"):
        search.validate(job, dict(probe, tree=dict(tree, seed="1")))
    for bad in (
        tree,
        dict(tree, by_last_decision={"1": {"deaths": 107}}),
        dict(tree, by_last_decision={"1": {"deaths": 109}, "2": {"deaths": -1}}),
    ):
        with pytest.raises(ValueError):
            search.validate(job, dict(probe, tree=bad))
    opened = dict(tree, status="open", reason="budget", nodes=tree["budget"] - 10)
    assert search.validate(job, dict(probe, tree=opened)) == "open"
    with pytest.raises(ValueError):
        search.validate(job, dict(probe, tree=dict(opened, status="death")))
    with pytest.raises(ValueError):
        search.validate(job, dict(probe, tree=dict(opened, reason="engine")))


def test_resume_requires_independent_verification_and_uses_the_same_source(tmp_path, monkeypatch):
    job, probe, tree = example()
    checked = dict(tree, by_last_decision={"2": {"deaths": 108, "min_heart_at_decision": 611}})
    measure = Mock(return_value=probe.copy())
    exhaust = Mock(return_value=tree)
    check = Mock(side_effect=[RuntimeError("interrupted"), checked])
    monkeypatch.setattr(search, "measure", measure)
    monkeypatch.setattr(search, "exhaust", exhaust)
    monkeypatch.setattr(search, "check", check)
    path = search.cache_file(tmp_path, job)
    changed = (job[0], dict(job[1], baseline=[1]), 0)
    assert path != search.cache_file(tmp_path, changed)
    with pytest.raises(RuntimeError, match="interrupted"):
        search.run(job, cache=tmp_path)
    assert path.with_suffix(".raw").exists() and not path.exists()
    result = search.run(job, cache=tmp_path)
    assert result == dict(probe, tree=checked)
    assert search.run(job, cache=tmp_path) == result
    measure.assert_called_once_with(job)
    exhaust.assert_called_once_with((job[0], job[1], 2**23))
    assert check.call_count == 2
    search.store(path, dict(result, tree=tree))
    with pytest.raises(ValueError):
        search.run(job, cache=tmp_path)


def test_verify_rejects_changed_probes_and_different_last_turns(monkeypatch):
    job, probe, tree = example()
    checked = dict(tree, by_last_decision={"2": {"deaths": 108, "min_heart_at_decision": 611}})
    case = (job, dict(probe, tree=checked), "death")
    monkeypatch.setattr(audit, "measure", Mock(return_value=dict(probe, median=120)))
    with pytest.raises(ValueError, match="estimate"):
        audit.verify(case, remeasure=True)
    other = dict(checked, by_last_decision={1: checked["by_last_decision"]["2"]})
    monkeypatch.setattr(audit, "check", Mock(return_value=other))
    with pytest.raises(ValueError, match="final decisions"):
        audit.verify(case, remeasure=False)


@pytest.mark.parametrize("fresh,probed,selected", [(False, 355, 16), (True, 175, 11)])
def test_frozen_trees_match_the_open_cohort_and_current_status(fresh, probed, selected):
    root = search.PLAN.parent if fresh else search.DATA
    rows = records(root / "resolution.jsonl.gz")
    previous = json.loads((root / "resources.json").read_text(encoding="utf8"))["groups"]["all"]
    assert len(rows) == previous["open"] == probed
    report = audit.summarize(rows, fresh)
    assert report == json.loads((root / "resolution.json").read_text(encoding="utf8"))
    counts = report["counts"]
    assert counts["probed"] == probed and counts["searched"] == selected
    assert counts["death"] + counts["open"] + counts["win"] == selected
    assert counts["skipped"] == probed - selected
    last = report["latest_decision_in_forced_losses"]
    assert sum(last.values()) == len(report["forced"]) == counts["death"]
    assert max(map(int, last)) == (4 if fresh else 5)
    _, wins, states = resolution_panel(fresh)
    actual = Counter(states.values())
    group = report["groups"]["all"]
    assert actual["win"] == len(wins) == group["win" if fresh else "wins"]
    assert actual["open"] == group["open"] == probed - counts["death"] - counts["win"]
    assert actual["death"] == group["death"] == previous["death"] + counts["death"]
    assert set(report["forced"]) == {key for key in rows if states[key] == "death"}
    assert min(row["previous_budget"] for row in rows.values()) == search.DEFAULT
    previous_trees = records(root / ("remaining.jsonl.gz" if fresh else "enumerated.jsonl.gz"))
    revisit = records(root / "revisit.jsonl.gz")
    for key, row in rows.items():
        assert states[key] == (row["tree"] or {}).get("status", "open")
        tree = previous_trees.get(key)
        if fresh:
            tree = tree["tree"]
        previous_limit = (tree or {}).get("budget", search.DEFAULT)
        assert row["previous_budget"] == revisit[key].get("budget", previous_limit)
    key = report["forced"][0]
    altered = dict(rows)
    altered[key] = dict(rows[key], tree=dict(rows[key]["tree"], hp=999))
    with pytest.raises(ValueError, match="initial HP"):
        list(audit.cases(altered, fresh))
    damaged = dict(rows)
    damaged.pop(next(iter(damaged)))
    with pytest.raises(ValueError, match="Missing open entrance"):
        list(audit.cases(damaged, fresh))
