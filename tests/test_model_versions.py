import csv
import json
from pathlib import Path

import pytest

from scripts.model_versions import check_versions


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
        check(tmp_path)
    finally:
        torch.set_num_threads(previous)
