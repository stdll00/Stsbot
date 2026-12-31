from copy import deepcopy

import pytest

from scripts.heart_learning import archive, battles, ledger, research, robustness, trials
from scripts.heart_learning.files import digest, read, write


def test_only_one_control_is_charged_and_reversals_count_on_other_draws():
    paths = [
        {"continuation": {"seconds": 1, "calls": 4, "nodes": 8}, "win": win}
        for win in (False, True, False)
    ]
    fork = {
        "seed": "one",
        "round": 1,
        "prefix": [2, 3],
        "alternatives": [{"actions": [1, 2]}, {"actions": [1, 3]}],
    }
    records = [
        {"fork": fork, "key": i, "paths": deepcopy(paths), "seconds": 4}
        for i in range(robustness.SAMPLES)
    ]
    records[0]["paths"][0]["win"] = True
    stats = robustness.summarize(records)
    assert stats["paths"] == 3 * robustness.SAMPLES
    assert stats["nodes"] == stats["paths"] * 8
    assert stats["forks"] == stats["fights"] == stats["lost"] == 1
    assert stats["edits"] == 2 and stats["gained"] == robustness.SAMPLES - 1
    assert stats["net_by_edit"] == {"-1": 1, str(robustness.SAMPLES - 1): 1}
    with pytest.raises(ValueError, match="Repeated"):
        robustness.summarize([*records, records[-1]])
    with pytest.raises(ValueError, match="Incomplete"):
        robustness.summarize(records[:-1])


def test_training_intervention_replays_both_paths_and_binds_the_public_prefix():
    tasks = robustness.jobs(ledger.RECORDS / "watcher/study", archive.training(), 2)
    first, second = next(tasks), next(tasks)
    assert first[:3] == second[:3] and first[3] != second[3]
    battles.setup()
    record = robustness.challenge(first)
    assert record["policy"] == digest(first[1])
    rows = robustness.comparisons((first, record))
    assert all(row["seed"] == first[0]["seed"] and row["pairs"] for row in rows)
    assert len(rows) > 0
    with pytest.raises(ValueError, match="Different resampled experiment"):
        robustness.comparisons((second, record))
    record["paths"][0]["win"] = not record["paths"][0]["win"]
    with pytest.raises(ValueError, match="Different resampled outcome"):
        robustness.comparisons((first, record))


def test_new_worlds_of_the_held_out_seed_cannot_train_its_own_comparison():
    rows = [{"seed": str(i), "pairs": [[3, [[0, 1]]]]} for i in range(5)]
    # A feature that occurs only for seed 0 cannot change its own score.
    rows[0]["pairs"] = [[3, [[1, 1]]]]
    extra = [{"seed": "0", "pairs": [[3, [[1, -10]]]]}]
    trial = robustness.compare_training(rows, extra, 0.03, margins=False)
    assert trial["augmented"] == trial["original"] and not trial["improves"]
    extra[0]["seed"] = "unknown"
    with pytest.raises(ValueError, match="training fights"):
        robustness.compare_training(rows, extra, 0.03, margins=False)


def test_resampling_must_follow_a_successful_turn_model_and_is_not_retried():
    trial = {
        "round": 0,
        "model": "turn",
        "proposal": {"turns": True, "endings": True, "penalty": 0.03, "search": {}},
        "dev": {"net": 3, "candidate": {"nodes": 90}},
        "single_changes": 2,
    }
    history = [trial]
    assert research.resampling_trial(history) is None
    latest = dict(trial, round=1, model="limits", dev={"net": 1, "candidate": {"nodes": 110}})
    latest["proposal"] = dict(trial["proposal"], limits=True)
    history.append(latest)
    assert research.resampling_trial(history) is None
    trial["rechecked"] = 8
    request = research.resampling_trial(history)
    assert request["resample_from"] == 2 and request["parent"] == 0
    assert request["turns"] and "limits" not in request
    assert research.inherited(request)["resample_from"] == 2
    history.append({"proposal": request})
    assert research.resampling_trial(history + [latest]) is None
    assert trials.no_new_examples(request, [], {"comparison": {"improves": False}})
    assert not trials.no_new_examples(request, [], {"comparison": {"improves": True}})


def test_only_accepted_resampling_evidence_can_be_inherited(tmp_path):
    folder = trials.directory(tmp_path, 3)
    store = folder / "resampling"
    extra = [{"seed": "training", "pairs": [[1, [[0, 2.0]]]]}]
    write(store / "labels.jsonl.gz", extra)
    write(store / "time.json", {"done": True, "seconds": 9})
    write(store / "inputs.json", {"samples": 5})
    write(store / "rollouts.jsonl.gz", [])
    report = {
        "seconds": 9,
        "inputs": digest(read(store / "inputs.json")),
        "rollouts": digest([]),
        "labels": digest(extra),
        "comparison": {"improves": False},
    }
    robustness.check(folder, report)
    write(folder / "result.json", {"resampling": report})
    with pytest.raises(ValueError, match="Cannot inherit"):
        robustness.inherit(tmp_path, 3, [])
    report["comparison"]["improves"] = True
    write(folder / "result.json", {"resampling": report})
    assert robustness.inherit(tmp_path, 3, []) == extra
    write(store / "labels.jsonl.gz", [])
    with pytest.raises(ValueError, match="Different saved"):
        robustness.check(folder, report)
    with pytest.raises(ValueError, match="Cannot inherit"):
        robustness.inherit(tmp_path, 3, [])
