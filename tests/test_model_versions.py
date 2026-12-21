import csv
import json
from pathlib import Path

import pytest

from scripts.model_versions import check_versions


def test_pages_build_connects_modules_and_models_to_the_same_commit(tmp_path):
    from scripts.build_pages import copy_site_asset

    revision = "a9" * 20
    for name, dependencies in {
        "index.html": ["advisor.mjs", "advisor.css", "versions.css"],
        "advisor.mjs": ["inference.mjs", "stats.mjs", "versions.mjs"],
        "seed.mjs": ["seed-worker.js", "versions.mjs"],
    }.items():
        dst = tmp_path / name
        copy_site_asset(Path("web") / name, dst, revision)
        for dependency in dependencies:
            assert f"./{dependency}?v={revision}" in dst.read_text(encoding="utf8")
    versions = tmp_path / "versions.json"
    copy_site_asset(Path("web/versions.json"), versions, revision)
    manifest = json.loads(versions.read_text(encoding="utf8"))
    assert manifest.pop("revision") == revision
    assert manifest == check_versions()


def test_browser_versions_match_models_and_history(tmp_path):
    info = check_versions()
    assert set(info["models"]) == {"ironclad", "silent", "defect", "watcher"}
    path = tmp_path / "broken.json"
    info["models"]["silent"]["sha256"] = "0" * 64
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="silent"):
        check_versions(path)


def test_research_entry_cannot_replace_browser_release(tmp_path):
    info = check_versions()
    for entry in info["history"]:
        entry["status"] = "research"
    path = tmp_path / "wrong-release.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="browser release"):
        check_versions(path)


def test_stale_release_is_not_live(tmp_path):
    info = check_versions()
    old = next(item for item in info["history"] if item["status"] == "past")
    old["status"] = "live"
    path = tmp_path / "stale.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Stale"):
        check_versions(path)


def test_mismatched_comparison_model(tmp_path):
    info = check_versions()
    info["previous"]["defect"]["sha256"] = info["models"]["defect"]["sha256"]
    path = tmp_path / "wrong-comparison.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="previous browser release for defect"):
        check_versions(path)


def test_keyed_comparison_matches_published_results():
    from sts_env import eval_seed

    entry = next(item for item in check_versions()["history"] if item["version"] == "v1.2")
    assert entry["hero"] == ["silent", "defect", "watcher"]
    games = [str(eval_seed(746105829, i)) for i in range(2000)]
    assert len(set(games)) == 2000
    act_three = []
    for hero, metric in zip(entry["hero"], entry["metrics"], strict=True):
        path = Path("experiments/browser-v1.2") / f"{hero}.csv"
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert [r["game_seed"] for r in rows] == games
        for key, family in (("before", "paired"), ("after", "keyed")):
            floors = [int(r[family + "_floor"]) for r in rows]
            assert round(sum(floors) / len(rows), 2) == metric[key]
            act_three.append(sum(int(r[family + "_act"]) >= 3 for r in rows))
            assert all(r[family + "_heart_killed"] == "0" for r in rows)
            assert all(r[family + "_keys"] == "3" for r in rows if r[family + "_act"] == "4")
            assert floors.count(56) == (5 if (hero, family) == ("watcher", "keyed") else 0)
    assert act_three == [5, 46, 35, 251, 0, 636]


def test_paired_release_matches_the_same_1000_seeds():
    info = check_versions()
    entry = next(item for item in info["history"] if item["version"] == "v1.1")
    assert entry["hero"] == ["silent", "defect", "watcher"]
    seeds = None
    for hero, metric in zip(entry["hero"], entry["metrics"], strict=True):
        path = Path("experiments/browser-v1.1") / f"{hero}.csv"
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        games = [r["game_seed"] for r in rows]
        assert len(set(games)) == len(rows) == 1000
        if seeds is None:
            seeds = games
        assert seeds == games
        for key, family in (("before", "student"), ("after", "paired")):
            floors = [int(r[family + "_floor"]) for r in rows]
            assert round(sum(floors) / len(rows), 2) == metric[key]
            assert max(floors) < 56


def test_exported_models_match_pytorch(tmp_path):
    import torch

    from scripts.check_students import check
    from scripts.seed_pages import bundle_students
    from stsbot.a20.environment import Runs
    from stsbot.a20.review import V

    schema = Runs(1, 0).schema
    meta = {
        "v": V,
        "columns": {k: [c.name for c in v.columns] for k, v in schema.tables.items()},
        "enums": schema.enums,
    }
    (tmp_path / "encoder.json").write_text(json.dumps(meta))
    bundle_students(tmp_path)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        # Include a late-game route with key assistance as well as short runs.
        check(tmp_path, {"defect": 14258142112050326651})
    finally:
        torch.set_num_threads(previous)
