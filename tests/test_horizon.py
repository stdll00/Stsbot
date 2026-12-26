import gzip
import json

import pytest
from sts_env import EVAL_BIT

from scripts import check_horizon as audit
from scripts import seed_audit
from scripts.model_versions import check_versions, combined_release, search_release, v17_model
from scripts.play_browser import parse_seed


def test_search_release_changes_only_one_encounter(tmp_path):
    info = check_versions()
    assert search_release(info, "ironclad") is None
    for h, spec in info["searchTrial"].items():
        baseline = combined_release(info, h) if h == "watcher" else v17_model(info, h)
        assert spec["from"] == baseline["version"]
        change = (
            {"heart": spec["budget"]}
            if h == "watcher"
            else {"city": {**baseline["search"]["city"], **spec["budget"]}}
        )
        assert search_release(info, h) == {
            **baseline,
            "version": "v1.10",
            "search": {**baseline["search"], **change},
        }
        assert "heart" not in baseline["search"]
    file = tmp_path / "versions.json"
    info["searchTrial"]["silent"]["budget"]["trials"] = 8
    file.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="Invalid search trial settings"):
        check_versions(file)


def test_development_rejects_eval_games_and_duplicates(monkeypatch):
    plan = audit.read(audit.ROOT / "plan.json")
    start = next(seed_audit.read_rows(audit.ROOT / "city-dev.jsonl.gz"))
    with pytest.raises(ValueError, match="training start"):
        audit.score_start({**start, "seed": start["seed"] | EVAL_BIT}, None)
    with pytest.raises(ValueError, match="training start"):
        audit.score_start({**start, "seed": 19}, None)
    original = seed_audit.read_rows
    monkeypatch.setattr(
        seed_audit,
        "read_rows",
        lambda path: iter([start, start]) if path.name == "city-dev.jsonl.gz" else original(path),
    )
    with pytest.raises(ValueError, match="training parent"):
        audit.development(plan)


def test_search_pairs_are_new_and_match_the_displayed_totals():
    info = check_versions()
    assert audit.results() == info["searchAudit"]
    assert audit.history() == info["searchTrial"]["watcher"]["history"]
    plan = audit.read(audit.ROOT / "plan.json")
    plan["masters"]["draw2"] = next(
        iter(audit.read(audit.DOUBLE / "confirm.json")["masters"].values())
    )
    with pytest.raises(ValueError, match="previously used"):
        audit.assignments(plan)


def test_unchanged_arrivals_are_required_before_an_encounter():
    plan = audit.read(audit.ROOT / "plan.json")
    groups = {(p, h): [(32, 33)] * 8 for p in plan["masters"] for h in audit.MODELS}
    with pytest.raises(ValueError, match="before the test encounter"):
        audit.charts(plan, groups)


def test_recorded_search_examples_match_full_native_games():
    samples = {}
    for hero, spec in check_versions()["searchTrial"].items():
        for example in spec["examples"]:
            code = example["seed"]
            with gzip.open(audit.ROOT.parent / "browser-v1.10" / f"match-{code}.json.gz") as gz:
                pair = json.load(gz)
            assert [run["version"] for run in pair] == [spec["from"], "v1.10"]
            key = hero, int(parse_seed(code))
            assert all((run["hero"], int(run["seed"])) == key for run in pair)
            old, new = frames = [[move["chosen"] for move in run["frames"]] for run in pair]
            fork = next(i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b)
            assert example["fork"] == [fork, audit.FIRST[hero], pair[1]["hp"]]
            assert pair[1]["frames"][fork]["floor"] == audit.FIRST[hero]
            samples[key] = frames
    for name in ("rows", "history"):
        for r in seed_audit.read_rows(audit.ROOT / f"{name}.jsonl.gz"):
            key = r["hero"], int(r["seed"])
            if key in samples:
                assert samples.pop(key) == r["actions"]
    assert not samples
