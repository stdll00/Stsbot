import csv
import json
from pathlib import Path

import pytest

from scripts.model_versions import check_versions, current_targets, v17_model


def published_metrics(info):
    return next(
        row["metrics"]
        for row in info["history"]
        if row["version"] == "v1.7" and row["status"] == "live"
    )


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
    info["previous"]["defect"]["sha256"] = info["archive"]["defect"][0]["sha256"]
    path = tmp_path / "wrong-comparison.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="previous browser release for defect"):
        check_versions(path)


def test_partial_release_preserves_the_original_benchmark(tmp_path):
    info = check_versions()
    old = next(item for item in info["history"] if item["version"] == "v1.2")
    assert current_targets(old) == set()
    old.update(status="live", retired=["silent"])
    assert current_targets(old) == {"defect", "watcher"}
    assert [m["version"] for m in info["archive"]["silent"]] == ["v1.6", "v1.5", "v1.4", "v1.3"]
    assert info["previous"]["silent"]["version"] == "v1.7"
    old.pop("retired")
    path = tmp_path / "overlap.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Stale"):
        check_versions(path)


@pytest.mark.parametrize("field", ["trials", "turns", "assist", "sha256"])
def test_late_search_is_pinned_to_the_current_silent_release(tmp_path, field):
    info = check_versions()
    assert "search" not in info["archive"]["silent"][3]
    assert "act3" not in info["archive"]["silent"][2]["search"]
    assert "city" not in info["archive"]["silent"][1]["search"]
    path = tmp_path / "wrong-search.json"
    info["models"]["silent"]["search"][field] = 0
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="silent"):
        check_versions(path)


@pytest.mark.parametrize("field", ["trials", "turns", "threshold", "sha256"])
def test_act3_search_is_pinned(tmp_path, field):
    info = check_versions()
    info["previous"]["silent"]["search"]["act3"][field] = 0
    path = tmp_path / "wrong-act3.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="silent"):
        check_versions(path)


@pytest.mark.parametrize("field", ["trials", "turns", "threshold", "sha256"])
def test_act2_boss_search_is_pinned(tmp_path, field):
    info = check_versions()
    info["previous"]["silent"]["search"]["city"][field] = 0
    path = tmp_path / "wrong-city.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="silent"):
        check_versions(path)


def test_archived_model_can_reuse_only_the_same_base_weights(tmp_path):
    info = check_versions()
    info["archive"]["silent"][0]["sha256"] = "0" * 64
    path = tmp_path / "wrong-archive.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="archived"):
        check_versions(path)


def test_saved_comparison_must_match_the_recording(tmp_path):
    info = check_versions()
    info["models"]["silent"]["examples"][0]["sha256"] = "0" * 64
    path = tmp_path / "wrong-recording.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="digest"):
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


def test_act3_comparison_reproduces_the_homepage():
    import gzip

    from sts_env import eval_seed

    info = check_versions()
    entry = next(item for item in info["history"] if item["version"] == "v1.5")
    folder = Path("experiments/browser-v1.5")
    with gzip.open(folder / "holdout.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40000 and "4万" in entry["sample"]
    games = set()
    reached = []
    for i, row in enumerate(rows):
        assert int(row["index"]) == i
        seed = int(row["game_seed"])
        assert seed == int(eval_seed(509374441, i)) and seed not in games
        games.add(seed)
        if int(row["prior_floor"]) < 34:
            assert row["prior_floor"] == row["planned_floor"] == row["deck_floor"]
        else:
            reached.append(i)
        for variant in ("prior", "deck", "planned"):
            floor = int(row[variant + "_floor"])
            assert (int(row[variant + "_hp50"]) > 0) == (floor >= 50)
    assert len(reached) == 2038
    for variant, expected in (
        ("prior", [538, 270, 38, 5, 2, 0]),
        ("deck", [559, 281, 43, 5, 2, 0]),
        ("planned", [585, 311, 44, 6, 3, 0]),
    ):
        floors = [int(r[variant + "_floor"]) for r in rows]
        assert [sum(f >= n for f in floors) for n in (45, 50, 51, 55, 56, 57)] == expected
        if variant != "deck":
            key = "before" if variant == "prior" else "after"
            assert [m[key] for m in entry["metrics"]] == expected[:3]
    assert [m["label"] for m in entry["metrics"]] == ["45階到達", "50階到達", "51階到達"]
    threshold = info["previous"]["silent"]["search"]["act3"]["threshold"]
    calls = fights = 0
    with gzip.open(folder / "holdout.jsonl.gz", "rt") as f:
        for i, log in zip(reached, map(json.loads, f), strict=True):
            assert log["index"] == i and log["prefix"]
            for floor, enemy, estimate, enabled in log["encounters"]:
                assert 35 <= floor < 49 and enemy in (26, 41, 43)
                assert 0 <= estimate <= 1 and enabled == int(estimate < threshold)
                calls += enabled
                fights += 1
    assert (calls, fights) == (1315, 1632)


def test_act3_encounter_parents_are_disjoint():
    import gzip
    from collections import Counter

    from sts_env import EVAL_BIT

    folder = Path("experiments/browser-v1.5")
    with gzip.open(folder / "encounters.jsonl.gz", "rt") as f:
        cases = list(map(json.loads, f))
    metadata = json.loads((folder / "train.json").read_text(encoding="utf8"))
    threshold = check_versions()["previous"]["silent"]["search"]["act3"]["threshold"]
    assert Counter(r["fold"] for r in cases) == {"fit": 1167, "dev": 242, "test": 254}
    seen = set()
    for fold, n, repeats in (("fit", 873, 24), ("dev", 195, 12), ("test", 190, 0)):
        part = [r for r in cases if r["fold"] == fold]
        seeds = {r["seed"] for r in part}
        assert len(seeds) == n and not seeds.intersection(seen)
        assert not any(s & EVAL_BIT for s in seeds)
        seen.update(seeds)
        if repeats:
            assert metadata[fold]["parents"] == n
            assert metadata[fold]["games"] == len(part) * repeats
        if fold == "test":
            planned = [r["planned" if r["estimate"] < threshold else "prior"] for r in part]
            assert sum(r["estimate"] < threshold for r in part) == 114
            assert sum(r["prior"]["win"] for r in part) == 179
            assert sum(r["win"] for r in planned) == 189
            assert sum(r["hp"] for r in planned) == 6432
    assert metadata["epoch"] == min(metadata["history"], key=lambda e: e["mse"])["epoch"]


def test_city_comparison_reproduces_the_homepage():
    from sts_env import EVAL_BIT, eval_seed

    from scripts.version_stats import (
        COUNT,
        MASTER,
        START,
        benchmark,
        city_floor,
        metrics,
        read_rows,
    )

    info = check_versions()
    threshold = info["archive"]["silent"][0]["search"]["city"]["threshold"]
    assert threshold == 0.5
    games = set()
    for split, start, count in (("selection", 0, 100000), ("holdout", START, COUNT)):
        prior, candidate = [], []
        for i, row in enumerate(read_rows(split), start):
            assert int(row["index"]) == i
            seed = int(row["game_seed"])
            assert seed & EVAL_BIT and seed == eval_seed(MASTER, i) and seed not in games
            games.add(seed)
            a, b = int(row["prior_floor"]), int(row["city_floor"])
            if a < 33:
                assert not row["boss"] and not row["estimate"] and a == b
            else:
                assert row["boss"] in {"Automaton", "Champ", "Collector"} and b >= 33
                assert 0 <= float(row["estimate"]) <= 1
            for name, floor in (("prior", a), ("city", b)):
                assert 0 <= floor <= 57
                assert (int(row[name + "_hp50"]) > 0) == (floor >= 50)
            prior.append(a)
            candidate.append(city_floor(row, threshold))
        assert len(prior) == count
        if split == "selection":
            stages = (33, 34, 45, 50, 51, 55, 56, 57)
            assert [sum(f >= n for f in prior) for n in stages] == [
                31665,
                5041,
                1400,
                704,
                78,
                13,
                10,
                0,
            ]
            assert [sum(f >= n for f in candidate) for n in stages] == [
                31665,
                6122,
                1663,
                824,
                106,
                17,
                10,
                1,
            ]

    # Only the later, disjoint starts contribute to the chart.
    data = benchmark(threshold)
    rule = info["previous"]["silent"]["search"]["city"]
    assert info["benchmark"] == benchmark(rule["threshold"], rule["minimum"])
    entry = next(item for item in info["history"] if item["version"] == "v1.6")
    assert entry["hero"] == data["hero"] and entry["metrics"] == metrics(data)
    assert data["count"] == 20000 and "2万" in entry["sample"]
    assert data["versions"] == [f"v1.{i}" for i in range(7)]
    assert [m["before"] for m in entry["metrics"]] == [1042, 289, 146]
    assert [m["after"] for m in entry["metrics"]] == [1271, 340, 165]
    by_floor = {stage["floor"]: stage["rows"] for stage in data["stages"]}
    assert by_floor[34][-1] == [1271, 434, 205]
    assert [r[0] for r in by_floor[56][-2:]] == [2, 3]
    assert [r[0] for r in by_floor[57][-2:]] == [0, 0]
    for stage in data["stages"]:
        n = stage["floor"]
        assert stage["rows"][-1] == [
            sum(f >= n for f in candidate),
            sum(a < n <= b for a, b in zip(prior, candidate, strict=True)),
            sum(b < n <= a for a, b in zip(prior, candidate, strict=True)),
        ]
        last = stage["rows"][0][0]
        for total, gained, lost in stage["rows"]:
            assert total == last + gained - lost
            last = total


def test_floor_33_preview_matches_both_native_runs():
    import gzip

    from scripts.version_stats import ROOT, read_rows

    info = check_versions()
    release = info["archive"]["silent"][0]
    example = info["models"]["silent"]["examples"][2]
    assert example["to"] == release["version"]
    with gzip.open(ROOT / f"match-{example['seed']}.json.gz") as f:
        old, new = json.load(f)
    assert old["version"] == example["from"] and new["version"] == release["version"]
    assert old["seed"] == new["seed"]
    row = next(r for r in read_rows("selection") if r["game_seed"] == str(new["seed"]))
    assert float(row["estimate"]) < release["search"]["city"]["threshold"]
    assert [row["prior_floor"], row["city_floor"]] == ["33", "57"]
    with gzip.open(ROOT / "selection.jsonl.gz", "rt") as f:
        log = next(t for t in map(json.loads, f) if t["index"] == int(row["index"]))
    for run, name in ((old, "prior"), (new, "city")):
        assert [f["chosen"] for f in run["frames"]] == log["prefix"] + log[name]
    assert not old["win"] and new["win"] and new["hp"] == 25


def test_city_training_uses_separate_parent_runs():
    import gzip
    from collections import Counter

    from sts_env import EVAL_BIT

    from scripts.train_city import SOURCE, entrances

    with gzip.open(SOURCE, "rt") as f:
        cases = list(map(json.loads, f))
    assert len({c["seed"] for c in cases}) == len(cases) == 3054
    assert all(c["actions"] and not c["seed"] & EVAL_BIT for c in cases)
    assert Counter(c["fold"] for c in cases) == {"fit": 2201, "dev": 435, "test": 418}
    assert Counter(c["boss"] for c in cases) == {"Champ": 999, "Automaton": 1035, "Collector": 1020}
    metadata = json.loads(SOURCE.with_name("city-fit.json").read_text(encoding="utf8"))
    for fold in ("fit", "dev"):
        for source in ("act2", "focus"):
            parents = {r["seed"] for r in entrances(source, fold)}
            assert len(parents) == metadata[fold][source]["parents"]
    with pytest.raises(ValueError, match="cohort"):
        list(entrances("act2", "test"))
    assert sum(r["games"] for r in metadata["fit"].values()) == 31251
    assert sum(r["states"] for r in metadata["fit"].values()) == 256457
    best = min(metadata["history"], key=lambda e: e["score"])
    assert best["score"] == metadata["best"] and best["epoch"] == 2


def test_browser_seed_parser():
    import argparse

    from scripts.play_browser import parse_seed

    assert parse_seed(" 573b8gb4kx5vd ") == 17581108320874744813
    assert parse_seed("O1") == parse_seed("01") == 1
    assert parse_seed("0") == 0
    for invalid in ("", "Z" * 13, "0" * 14, "1-1", "１２３"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_seed(invalid)


def test_exported_models_match_pytorch(tmp_path):
    import torch

    from scripts.check_students import check
    from scripts.play_browser import metadata
    from scripts.seed_pages import bundle_students
    from stsbot.a20.environment import Runs

    meta = metadata(Runs(1, 0))
    (tmp_path / "encoder.json").write_text(json.dumps(meta))
    bundle_students(tmp_path)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        # Include a late-game route with key assistance as well as short runs.
        check(tmp_path, {"defect": 14258142112050326651, "silent": 16260378068595104715})
    finally:
        torch.set_num_threads(previous)


def test_release_17_reuses_the_published_policy_and_distinct_assistance(tmp_path):
    info = check_versions()
    assert {r["version"] for r in info["models"].values()} == {"v1.7", "v1.17"}
    for hero in info["models"]:
        model = v17_model(info, hero)
        assert model["version"] == "v1.7"
        previous = info["archive"]["silent"][0] if hero == "silent" else info["previous"][hero]
        assert model["sha256"] == previous["sha256"]
        assert model["search"] != previous.get("search")
        broken = check_versions()
        v17_model(broken, hero)["search"] = previous.get("search")
        path = tmp_path / (hero + ".json")
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=hero):
            check_versions(path)
    assert info["previous"]["ironclad"]["version"] == "v1.0"
    assert [info["previous"][h]["version"] for h in ("defect", "watcher")] == ["v1.2"] * 2


def test_latest_silent_gate_on_two_additional_cohorts():
    from sts_env import eval_seed

    from scripts.version_stats import MASTER, read_rows

    info = check_versions()
    rule = info["previous"]["silent"]["search"]["city"]
    metric = next(m for m in published_metrics(info) if m["hero"] == "silent")
    folder = Path("experiments/browser-v1.7")
    stages = (34, 45, 50, 51, 55, 56, 57)
    totals = [0, 0]
    seen = set()
    for split, start, expected in (
        ("silent", 143360, [[6135, 1619, 839, 127, 20, 11, 0], [6331, 1729, 907, 134, 23, 10, 0]]),
        (
            "silent-repeat",
            245760,
            [[6066, 1628, 817, 100, 11, 6, 0], [6319, 1691, 858, 111, 12, 7, 0]],
        ),
    ):
        floors = [[], []]
        for i, row in enumerate(read_rows(split, folder), start):
            seed = int(row["seed"])
            assert int(row["index"]) == i and seed == eval_seed(MASTER, i) and seed not in seen
            seen.add(seed)
            a, b = int(row["v16_floor"]), int(row["candidate_floor"])
            old, new = int(row["v16_search"]), int(row["candidate_search"])
            if a >= 33:
                p = float(row["estimate"])
                assert 0 <= p <= 1 and b >= 33
                assert old == (p < 0.5)
                assert new == (rule["minimum"] <= p < rule["threshold"])
            else:
                assert not row["estimate"] and old == new == 0
            if old == new:
                assert a == b
            for j, f in enumerate((a, b)):
                floors[j].append(f)
        for j, values in enumerate(floors):
            assert len(values) == 100000
            assert [sum(x >= n for x in values) for n in stages] == expected[j]
            totals[j] += expected[j][0]
    assert (metric["before"], metric["after"], metric["count"]) == (*totals, len(seen))


@pytest.mark.parametrize("hero", ["defect", "watcher"])
def test_character_boss_training_and_evaluation_splits(hero):
    import gzip

    from sts_env import EVAL_BIT, eval_seed

    from scripts.train_city import entrances
    from scripts.version_stats import city_floor, read_rows

    info = check_versions()
    rule = info["models"][hero]["search"]["city"]
    metric = next(m for m in published_metrics(info) if m["hero"] == hero)
    folder = Path("experiments/browser-v1.7")
    training = json.loads((folder / f"{hero}-fit.json").read_text(encoding="utf8"))
    assert training["best"] == min(e["score"] for e in training["history"])
    seen = set()
    with gzip.open(folder / f"{hero}-encounters.jsonl.gz", "rt") as f:
        cases = list(map(json.loads, f))
    for split in ("fit", "dev"):
        parents = {r["seed"] for r in entrances(hero, split)}
        assert len(parents) == training[split][hero]["parents"]
        assert not seen.intersection(parents) and not any(x & EVAL_BIT for x in parents)
        seen.update(parents)
    assert len(cases) == len(seen) and all(c["actions"] and c["seed"] in seen for c in cases)
    for name, master, count in ((hero + "-dev", 351622701, 1024), (hero, 351622773, 3072)):
        data = list(read_rows(name, folder))
        assert len(data) == count
        for i, row in enumerate(data):
            seed = int(row["game_seed"])
            assert int(row["index"]) == i and seed == eval_seed(master, i) and seed not in seen
            seen.add(seed)
            if int(row["prior_floor"]) < 33:
                assert row["prior_floor"] == row["city_floor"] and not row["estimate"]
            else:
                assert int(row["city_floor"]) >= 33 and 0 <= float(row["estimate"]) <= 1
            for model in ("prior", "city"):
                assert (int(row[model + "_floor"]) >= 50) == (int(row[model + "_hp50"]) > 0)
        if name == hero:
            before = sum(int(r["prior_floor"]) >= 34 for r in data)
            after = sum(city_floor(r, rule["threshold"]) >= 34 for r in data)
            assert (metric["before"], metric["after"], metric["count"]) == (before, after, count)


def test_ironclad_protection_replays_the_changed_runs():
    import gzip

    from sts_env import eval_seed

    from scripts.version_stats import read_rows
    from stsbot.a20.environment import Runs

    info = check_versions()
    metric = next(m for m in published_metrics(info) if m["hero"] == "ironclad")
    folder = Path("experiments/browser-v1.7")
    with gzip.open(folder / "ironclad.jsonl.gz", "rt") as f:
        tails = {r["index"]: r for r in map(json.loads, f)}
    with gzip.open("experiments/five_hour/ironclad-previous.jsonl.gz", "rt") as f:
        original = list(map(json.loads, f))
    data = list(read_rows("ironclad", folder))
    assert len(data) == metric["count"] == 1000
    assert len(tails) == 14
    for i, (row, src) in enumerate(zip(data, original, strict=True), 12000):
        seed = int(row["game_seed"])
        assert int(row["index"]) == src["index"] == i
        assert seed == src["game_seed"] == eval_seed(2026, i)
        assert src["model_sha256"] == info["models"]["ironclad"]["sha256"]
        for version in ("prior", "protected"):
            outcome = src
            if i in tails:
                r = tails[i]
                actions = src["actions"][: r["shared"]] + r[version]
                game = Runs(1, 2026, [seed], character="ironclad")
                keys = [
                    game.schema.col("scalars", k + "_key") for k in ("ruby", "emerald", "sapphire")
                ]
                for j, action in enumerate(actions):
                    if j == len(actions) - 1:
                        held = game.observe()["scalars"][0, keys].sum()
                    assert bool(game.step([action])["terminated"][0]) == (j == len(actions) - 1)
                outcome = dict(game.result(0), keys=int(held))
            assert outcome["floor"] == int(row[version + "_floor"])
            assert outcome["keys"] == int(row[version + "_keys"])
            assert outcome["heart_killed"] == int(row[version + "_win"])
    assert (
        [metric["before"], metric["after"]]
        == [sum(int(r[version + "_win"]) for r in data) for version in ("prior", "protected")]
        == [924, 925]
    )


def test_all_character_comparison_charts_match_the_release():
    from scripts.version_stats import comparisons

    info = check_versions()
    assert info["comparisons"] == comparisons()
    metrics = published_metrics(info)
    assert [m["hero"] for m in metrics] == list(info["models"])
    for chart, metric in zip(info["comparisons"], metrics, strict=True):
        hero = chart["hero"]
        assert hero == metric["hero"] and chart["count"] == metric["count"]
        assert chart["versions"] == [
            "v1.6" if hero == "silent" else info["previous"][hero]["version"],
            "v1.7",
        ]
        for stage in chart["stages"]:
            (before, _, _), (after, gained, lost) = stage["rows"]
            assert before + gained - lost == after
            if stage["label"] == metric["label"]:
                assert (before, after) == (metric["before"], metric["after"])


def test_heart_badges_count_every_recorded_start(tmp_path):
    from scripts.heart_badges import HEROES, SOURCES, count, readme_link, write

    assert SOURCES.keys() == HEROES.keys()
    write(tmp_path)
    readme = Path("README.md").read_text(encoding="utf8")
    for hero, source in SOURCES.items():
        wins, total = count(*source)
        svg = (tmp_path / f"{hero}.svg").read_text(encoding="utf8")
        assert f">{wins:,} / {total:,}</text>" in svg
        assert readme_link(hero) in readme, f"Link the {hero} badge to its evaluation"
    summary = json.loads(Path("experiments/silent-transfer/summary.json").read_text("utf8"))
    assert count(*SOURCES["silent"]) == (summary["heart_killed"], summary["starts"])


def test_heart_badge_keeps_rare_wins_visible():
    from scripts.heart_badges import badge

    assert ">0.0005%</text>" in badge("silent", 1, 200000)
    assert ">0.2%</text>" in badge("watcher", 3, 1536)
    assert ">91.6%</text>" in badge("silent", 938, 1024)
    assert ">0%</text>" in badge("defect", 0, 1024)


def test_watcher_replay_keeps_identical_card_copies_in_legal_order(tmp_path):
    import gzip
    import runpy

    import numpy as np

    from scripts.play_browser import NativeSearch, metadata
    from scripts.seed_pages import bundle_students
    from stsbot.a20.environment import Runs

    model = check_versions()["models"]["watcher"]
    with gzip.open(f"experiments/browser-v1.7/match-{model['example']}.json.gz") as f:
        _, run = json.load(f)
    bundle_students(tmp_path)
    game = Runs(1, 2026, [int(run["seed"])], character="watcher")
    bridge = NativeSearch(game)
    load = runpy.run_path(str(tmp_path / "policy.py"))["load_policy"]
    predict = load(
        metadata(game), "watcher", tmp_path, search=model["search"], advance=bridge.advance
    )
    for i, frame in enumerate(run["frames"][:339]):
        if i in (80, 313, 338) or frame["floor"] == 33:
            obs = {k: v[0] for k, v in game.observe().items()}
            result = bridge.predict(predict, obs)
            legal = np.flatnonzero(obs["mask"])
            scores = result["scores"]
            if i in (80, 313):
                # Strike+ and Consecrate copies can occupy different SIMD lanes on the CPU.
                ids = [9, 23] if i == 80 else [1, 29]
                assert [
                    a for a, score in zip(legal, scores, strict=True) if score == max(scores)
                ] == ids
            action = result.get("search", {}).get("action", legal[np.argmax(scores)])
            assert action == frame["chosen"]
        assert not game.step([frame["chosen"]])["terminated"][0]
