import csv
import json
from pathlib import Path

import pytest

from scripts.model_versions import check_versions, current_targets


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


def test_partial_release_preserves_the_original_benchmark(tmp_path):
    info = check_versions()
    old = next(item for item in info["history"] if item["version"] == "v1.2")
    assert current_targets(old) == {"defect", "watcher"}
    assert info["previous"]["silent"]["version"] == "v1.3"
    old.pop("retired")
    path = tmp_path / "overlap.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Stale"):
        check_versions(path)


@pytest.mark.parametrize("field", ["trials", "turns", "threshold", "sha256"])
def test_late_search_is_pinned_to_the_current_silent_release(tmp_path, field):
    info = check_versions()
    assert "search" not in info["previous"]["silent"]
    path = tmp_path / "wrong-search.json"
    info["models"]["silent"]["search"][field] = 0
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="silent"):
        check_versions(path)


def test_city_route_results_use_the_separate_2000_seed_evaluation():
    from sts_env import eval_seed

    entry = next(item for item in check_versions()["history"] if item["version"] == "v1.3")
    assert entry["hero"] == "silent"
    seen = set()
    for split, seed, advances in (
        ("selection", 918472103, [36, 86, 108]),
        ("holdout", 869351267, [45, 116, 116]),
    ):
        path = Path("experiments/browser-v1.3") / f"{split}.csv"
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        games = [int(r["game_seed"]) for r in rows]
        assert games == [int(eval_seed(seed, i)) for i in range(2000)]
        assert len(set(games)) == 2000 and not seen.intersection(games)
        seen.update(games)
        for family, expected in zip(("keyed", "route", "city"), advances, strict=True):
            assert sum(int(r[family + "_act"]) >= 3 for r in rows) == expected
            assert all(r[family + "_heart_killed"] == "0" for r in rows)
        for row in rows:
            a, b = int(row["route_floor"]), int(row["city_floor"])
            assert a == b or min(a, b) >= 33
        if split == "holdout":
            for family, key in (("keyed", "before"), ("city", "after")):
                reached = sum(int(r[family + "_floor"]) >= 33 for r in rows)
                passed = sum(int(r[family + "_act"]) >= 3 for r in rows)
                values = (reached / len(rows), passed / reached, passed / len(rows))
                assert [m[key] for m in entry["metrics"]] == [round(x * 100, 2) for x in values]


def test_city_policy_only_changes_combat_on_floor_33(tmp_path):
    import torch

    from stsbot.a20.environment import Runs
    from stsbot.a20.student import Student

    model = Student.load(Path("models/a20/silent/city-route.npz"), "silent")
    games = Runs(6, 12, character="silent")
    x = model.encoder(games.schema)(games.observe())
    x.state[:, 1] = torch.tensor([32, 33, 33, 34, 50, 56]) / 57
    x.state[:, 6] = torch.tensor([1, 0, 1, 1, 1, 1]) / 6
    model.save(tmp_path / "copy.npz")
    saved = Student.load(tmp_path / "copy.npz", "silent")
    with torch.inference_mode():
        before = model(x)
        model.city = None
        control = model(x)
        for a, b, copy in zip(before, control, saved(x), strict=True):
            keep = [0, 1, 3, 4, 5]
            torch.testing.assert_close(a[keep], b[keep], rtol=0, atol=0)
            torch.testing.assert_close(a, copy)
        assert before[1][2] != control[1][2]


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


def test_silent_search_benchmarks():
    import gzip

    from sts_env import eval_seed

    info = check_versions()
    entry = next(item for item in info["history"] if item["version"] == "v1.4")
    assert entry["hero"] == "silent"
    folder = Path("experiments/browser-v1.4")
    seen = set()
    for name, master, count in (
        ("selection", 721956331, 20000),
        ("review", 721956379, 40000),
        ("holdout", 721956443, 40000),
    ):
        with gzip.open(folder / (name + ".csv.gz"), "rt") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count
        reached = []
        for i, r in enumerate(rows):
            seed = int(r["game_seed"])
            assert int(r["index"]) == i and seed == int(eval_seed(master, i))
            assert seed not in seen
            seen.add(seed)
            if int(r["prior_floor"]) >= 50:
                reached.append(i)
            else:
                assert r["planned_floor"] == r["prior_floor"] and r["search50"] == "0"
            for version in ("prior", "planned"):
                floor = int(r[version + "_floor"])
                assert int(r[version + "_win"]) == int(floor == 57)
                if floor >= 53:
                    assert r[version + "_keys"] == "3"
        with gzip.open(folder / (name + ".jsonl.gz"), "rt") as f:
            for i, log in zip(reached, map(json.loads, f), strict=True):
                assert log["index"] == i and log["prefix"] and log["prior"] and log["planned"]
                if rows[i]["search50"] == "0" and int(rows[i]["prior_floor"]) <= 51:
                    assert log["prior"] == log["planned"]
        if name == "holdout":
            assert str(count // 10000) + "万" in entry["sample"]
            for version, field in (("prior", "before"), ("planned", "after")):
                floors = [int(r[version + "_floor"]) for r in rows]
                assert [m[field] for m in entry["metrics"]] == [
                    sum(floor >= stage for floor in floors) for stage in (51, 55, 56)
                ]


def test_exported_models_match_pytorch(tmp_path):
    import torch

    from scripts.check_students import check
    from scripts.seed_pages import bundle_students
    from stsbot.a20.environment import Runs
    from stsbot.a20.review import V

    game = Runs(1, 0)
    schema = game.schema
    meta = {
        "v": V,
        "tables": [(k, v.dtype.str, v.shape[1:]) for k, v in game.observe().items()],
        "columns": {k: [c.name for c in v.columns] for k, v in schema.tables.items()},
        "enums": schema.enums,
    }
    (tmp_path / "encoder.json").write_text(json.dumps(meta))
    bundle_students(tmp_path)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        # Include a late-game route with key assistance as well as short runs.
        check(tmp_path, {"defect": 14258142112050326651, "silent": 16260378068595104715})
    finally:
        torch.set_num_threads(previous)
