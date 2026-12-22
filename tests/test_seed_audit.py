import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sts_env import EVAL_BIT, eval_seed, train_seed

from scripts import mixed_city, seed_audit
from scripts.model_versions import MODELS, check_versions
from scripts.train_city import balanced_weights, dataset, fit, fold_of

ARCHIVE = Path("experiments/generalization-v1.7")


def test_browser_numbers_are_recomputed_from_every_match(tmp_path):
    plan = json.loads((ARCHIVE / "plan.json").read_text(encoding="utf8"))
    assert plan["releases"] == seed_audit.freeze(tmp_path, archived=True)
    data = seed_audit.charts(ARCHIVE)
    assert check_versions()["seedAudit"] == data
    assert sum(d["count"] for d in data) == 3336
    for d in data:
        for stage in d["stages"]:
            (before, _, _), (after, gained, lost) = stage["rows"]
            assert after - before == gained - lost
            assert ("interval" in stage) == (d["panel"] == "fresh" and gained + lost >= 10)


def test_draw_rotates_only_the_fresh_seeds_and_pairs_each_character(monkeypatch):
    draws = iter([218, 219])
    monkeypatch.setattr(seed_audit.secrets, "randbits", lambda bits: next(draws))
    first, second = [seed_audit.new_plan({}, (3, 5), (2, 1)) for _ in range(2)]
    assert first["masters"][0] == second["masters"][0]
    assert first["masters"][1] != second["masters"][1]
    a, b = map(seed_audit.tasks, (first, second))
    assert len(a) == 3 * 8 + 3
    for job, new in zip(a, b, strict=True):
        panel, hero, index, seed = job
        assert seed & EVAL_BIT
        assert job[:3] == new[:3]
        assert (seed == new[3]) == (panel == "fixed")
        assert seed == eval_seed(first["masters"][int(panel == "fresh")], index)
    for hero in MODELS:
        assert [i for panel, h, i, _ in a if h == hero and panel == "fixed"] == list(
            range(first["counts"][hero][0])
        )


def test_fail_closed_on_bad_seed_bad_fold_or_repeated_record(monkeypatch):
    plan = seed_audit.new_plan({}, (1, 1), (1, 1))
    with pytest.raises(ValueError, match="incomplete"):
        seed_audit.results(plan, [{"panel": "fixed", "hero": "watcher", "index": 0, "seed": "0"}])
    with pytest.raises(ValueError):
        seed_audit.results(plan, [])
    with pytest.raises(ValueError, match="Previously used"):
        monkeypatch.setattr(seed_audit, "RESERVED", {seed_audit.FIXED: 1})
        seed_audit.tasks(plan)
    monkeypatch.setattr(seed_audit, "eval_seed", lambda m, i: EVAL_BIT)
    with pytest.raises(ValueError, match="Overlapping"):
        seed_audit.tasks(plan)
    monkeypatch.setattr(seed_audit, "eval_seed", lambda m, i: 1)
    with pytest.raises(ValueError, match="non-evaluation"):
        seed_audit.tasks(plan)


def test_replay_checks_the_end_and_legal_moves():
    row = next(seed_audit.read_rows(ARCHIVE / "rows.jsonl.gz"))
    seed_audit.replay([row])
    wrong = copy.deepcopy(row)
    wrong["floors"] = [2, 2]
    with pytest.raises(ValueError, match="outcome"):
        seed_audit.replay([wrong])
    row["actions"][0][0] = -1
    with pytest.raises(ValueError, match="out of range"):
        seed_audit.replay([row])


def test_balancing_uses_whole_parents_not_turns():
    weights = balanced_weights([np.array([1, 1, 1, 2]), np.array([3, 3])])
    np.testing.assert_allclose(weights, [0.5, 0.5, 0.5, 1.5, 1.5, 1.5])
    assert weights.mean() == 1
    with pytest.raises(ValueError, match="Overlapping"):
        balanced_weights([np.array([1, 2]), np.array([1])])


def test_folds_cannot_change_via_rollout_cache(tmp_path):
    assert list(map(fold_of, [0, 13, 14, 16, 17, 19])) == [
        "fit",
        "fit",
        "dev",
        "dev",
        "test",
        "test",
    ]
    with pytest.raises(ValueError, match="training seeds"):
        fold_of(eval_seed(1, 0))
    with pytest.raises(ValueError, match="Invalid fresh"):
        dataset(tmp_path, "test", "cpu", "silent", fresh=(tmp_path, {16}))
    with pytest.raises(ValueError, match="only training"):
        fit(tmp_path, tmp_path / "bad.npz", "cpu", 1, fresh={"test": None})
    np.savez(tmp_path / "fresh-test.npz", parents=[17, 19], y=np.ones((2, 4)))
    with pytest.raises(ValueError, match="Mixed folds"):
        dataset(tmp_path, "test", "cpu", "silent", fresh=(tmp_path, {17, 18}))


def test_recover_interrupted_draw_and_reject_parent_leakage(tmp_path, monkeypatch):
    master = 2**61 + 999

    def draw():
        assert not (tmp_path / "mix.json").exists()
        return master

    def parents(hero, seeds, device):
        assert (tmp_path / "mix.json").exists()
        for i, seed in enumerate(seeds):
            assert seed == train_seed(master, 0, i)
            yield {"index": i, "actions": [1], "seed": seed, "fold": fold_of(seed)}

    monkeypatch.setattr(mixed_city, "draw_master", draw)
    monkeypatch.setattr(mixed_city, "fresh_entrances", parents)
    mixed_city.generate(tmp_path, "defect", 80, "cpu")
    path = tmp_path / "fresh.jsonl.gz"
    path.unlink()
    mixed_city.generate(tmp_path, "defect", 12, "cpu", resume=True)
    plan, banks = mixed_city.load_parents(tmp_path, "defect")
    assert plan["starts"] == 80
    assert sum(map(len, banks.values())) == 80 and all(banks.values())
    with pytest.raises(FileExistsError):
        mixed_city.generate(tmp_path, "defect", 12, "cpu")
    with gzip.open(path, "at") as stream:
        stream.write(json.dumps(banks["fit"][0]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        mixed_city.load_parents(tmp_path, "defect")


@pytest.mark.parametrize("hero", mixed_city.COHORTS)
def test_mixed_selection_uses_dev_and_has_an_unseen_test_fold(hero):
    root = ARCHIVE / hero
    plan, parents = mixed_city.load_parents(root, hero)
    assert plan["starts"] == 3072
    assert sum(map(len, parents.values())) < plan["starts"]
    selected = json.loads((root / "selection.json").read_text(encoding="utf8"))
    result = json.loads((root / "test.json").read_text(encoding="utf8"))
    scores = selected["dev"]
    expected = [71321010, train_seed(plan["master"], 2, 0) % 2**32]
    assert set(scores) == {f"init-{seed}.npz" for seed in expected}
    assert selected["candidate"] == min(scores, key=scores.get)
    assert (
        selected["sha256"]
        == hashlib.sha256((root / selected["candidate"]).read_bytes()).hexdigest()
    )
    assert result["candidate"]["sha256"] == selected["sha256"]
    for file, score in scores.items():
        logs = json.loads((root / file).with_suffix(".json").read_text(encoding="utf8"))
        assert score == logs["best"] == min(step["score"] for step in logs["history"])
        assert all(logs[fold]["fresh"]["parents"] == len(parents[fold]) for fold in ("fit", "dev"))
    assert result["test"]["fresh"]["parents"] == len(parents["test"])
    for model in ("published", "candidate"):
        assert result[model]["score"] == pytest.approx(np.dot(result[model]["mse"], [1, 1.1, 0.65]))
