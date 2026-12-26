import gzip
import json

import pytest

from scripts import check_endgame, confirm_mixed, seed_audit
from scripts.model_versions import check_versions, trial_release, v17_model
from scripts.play_browser import parse_seed


def test_trials_only_extend_the_published_policy_at_act_four(tmp_path):
    info = check_versions()
    assert trial_release(info, "ironclad") is None
    for hero, start in check_endgame.START.items():
        live = v17_model(info, hero)
        trial = trial_release(info, hero)
        assert "final" not in live["search"]
        assert trial["sha256"] == live["sha256"]
        assert trial["search"] == {
            **live["search"],
            "final": {"first": start, "trials": 4, "turns": 2},
        }
    path = tmp_path / "bad.json"
    info["victories"]["watcher"]["heart"][0] -= 1
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Incorrect Heart victory"):
        check_versions(path)


def test_first_decision_change_must_fall_in_the_trial_window():
    row = next(
        r for r in seed_audit.read_rows(check_endgame.ROOT / "prior.jsonl.gz") if r["actions"][1]
    )
    seed_audit.replay([row], shared_until=check_endgame.START)
    row["actions"][1][0] += 1
    with pytest.raises(ValueError, match="early policy"):
        seed_audit.replay([row], shared_until=check_endgame.START)


def test_trial_examples_match_recorded_actions():
    root = check_endgame.ROOT
    examples = {}
    for hero, spec in check_versions()["trial"].items():
        for example in spec["examples"]:
            seed = example["seed"]
            with gzip.open(root / f"match-{seed}.json.gz") as stream:
                pair = json.load(stream)
            key = (hero, parse_seed(seed))
            assert all(int(r["seed"]) == key[1] and r["hero"] == hero for r in pair)
            examples[key] = [[f["chosen"] for f in run["frames"]] for run in pair]
    for file in ("prior", "blind"):
        for row in seed_audit.read_rows(root / f"{file}.jsonl.gz"):
            key = row["hero"], int(row["seed"])
            if key in examples:
                assert examples.pop(key) == row["actions"]
    # The Defect example came from the independent City model comparison.
    for row in seed_audit.read_rows(check_endgame.EARLIER / "repeats/rows.jsonl.gz"):
        key = row["hero"], int(row["seed"])
        if key in examples:
            assert key[0] == "defect" and examples.pop(key)[0] == row["actions"][0]
    assert not examples


def test_random_trials_include_losses_and_both_directions_of_change():
    assert check_versions()["endgameAudit"] == check_endgame.charts()
    results = {(s["panel"], s["hero"]): s for s in check_endgame.totals()}
    expected = {
        ("blind1", "watcher"): (2048, 8, 6, 1, 0),
        ("blind2", "watcher"): (2048, 4, 4, 0, 1),
        ("blind1", "defect"): (2048, 2, 2, 0, 0),
        ("blind2", "defect"): (2048, 1, 1, 0, 0),
        ("historical", "silent"): (37, 37, 37, 1, 2),
        ("historical", "watcher"): (36, 23, 26, 0, 1),
        ("historical", "defect"): (8, 3, 3, 0, 0),
        ("remaining", "silent"): (98656, 3, 6, 0, 0),
    }
    assert results.keys() == expected.keys()
    for key, result in results.items():
        late = tuple(row[0] for s in result["stages"] if s["floor"] >= 56 for row in s["rows"])
        assert (result["count"], *late) == expected[key]


def test_mixed_repeats_use_the_registered_draws_and_cannot_overlap():
    path = check_endgame.EARLIER / "repeats"
    plan = json.loads((path / "plan.json").read_text(encoding="utf8"))
    jobs = confirm_mixed.panels(plan)
    data = confirm_mixed.results(plan, jobs, seed_audit.read_rows(path / "rows.jsonl.gz"))
    assert (path / "report.md").read_text(encoding="utf8").strip() == seed_audit.report(
        data
    ).strip()
    assert len(jobs) == 2352 and len({j[-1] for j in jobs}) == 768
    plan["masters"][1] = plan["masters"][0]
    with pytest.raises(ValueError, match="Reused evaluation seed"):
        confirm_mixed.panels(plan)
