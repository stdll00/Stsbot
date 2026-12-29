from argparse import Namespace

import pytest

from scripts.heart_learning import allocation, ledger
from scripts.heart_learning.files import read, write


def test_gain_per_start_and_time_guides_a_bounded_budget(tmp_path):
    root = tmp_path / "silent"
    write(root / "registry.json", {"cycle": 2})
    write(root / "dev/cohort.json", {"n": 200})
    write(root / "cycles/001/selection.json", {"through": 2})
    write(root / "cycles/002/selection.json", {"through": 5})
    for split in ("validation", "final"):
        folder = root / "cycles/002" / split
        folder.mkdir()
        (folder / "report.json").write_text("unreadable")
    for i, gain in enumerate((3, -1, 0), start=2):
        result = {
            "incremental_kills": gain,
            "search_seconds": 2,
            "fit_seconds": 1,
            "choice_seconds": 1,
            "dev": {"candidate": {"nodes": 40, "calls": 20, "inference_seconds": 6}},
        }
        if i == 4:
            result["reused_from"] = 2
        write(root / f"study/rounds/{i:03d}/result.json", result)
    assert allocation.feedback(root, "silent", 3) is None
    report = allocation.feedback(root, "silent", 2)
    assert report["rounds"] == [2, 5] and report["additional_kills"] == 3
    assert report["candidate_calls"] == 40 and report["candidate_nodes"] == 80
    assert report["seconds"] == 24 and report["gain_per_start_hour"] == 2.25
    folder = root / "study/rounds/004"
    result = read(folder / "result.json")
    write(folder / "result.json", dict(result, proposal={"supply": {}}, diagnosis_seconds=1))
    write(
        folder / "supply/cohort.json", {"seconds": 7, "calls": 1000, "n": 200, "reached": {"56": 0}}
    )
    write(folder / "supply/reference.jsonl.gz", [])
    updated = allocation.feedback(root, "silent", 2)
    assert updated["training_refill_seconds"] == 7 and updated["seconds"] == 32
    assert updated["gain_per_start_hour"] < report["gain_per_start_hour"]
    evidence = dict.fromkeys(allocation.ORDER)
    assert allocation.distribute(evidence, 9) == dict.fromkeys(allocation.ORDER, 9)
    evidence["silent"] = report
    evidence["defect"] = dict(report, gain_per_start_hour=report["gain_per_start_hour"] / 3)
    with pytest.raises(ValueError, match="Positive"):
        allocation.distribute(evidence, 0)
    assert allocation.distribute(evidence, 1) == dict.fromkeys(allocation.ORDER, 1)
    counts = allocation.distribute(evidence, 10)
    assert sum(counts.values()) == 40 and all(n >= 1 for n in counts.values())
    assert counts["silent"] > counts["defect"] > counts["watcher"]


def test_four_character_campaign_resumes_frozen_allocation_and_skips_completed_studies(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "published")
    calls = []

    def execute(request):
        cycle, ch = request.cycles, request.character
        calls.append((cycle, ch, request.rounds))
        assert request.root == tmp_path / "work" / ch
        if len(calls) == 2:
            raise RuntimeError("interrupt during the second study")
        if cycle == 1:
            write(request.root / "cycles/001/selection.json", {"through": 1})
            write(request.root / "dev/cohort.json", {"n": 10})
            write(
                request.root / "study/rounds/000/result.json",
                {
                    "incremental_kills": int(ch == "defect"),
                    "search_seconds": 1,
                    "fit_seconds": 1,
                    "development_seconds": 1,
                    "dev": {"candidate": {"calls": 20, "nodes": 10, "inference_seconds": None}},
                },
            )
        write(request.root / "registry.json", {"cycle": cycle})

    args = Namespace(action="run", cycles=2, rounds=9, root=tmp_path / "work", freeze=False)
    with pytest.raises(RuntimeError, match="interrupt"):
        allocation.run(args, execute)
    assert calls == [(1, "watcher", 9), (1, "silent", 9)]
    args.rounds = 4
    allocation.run(args, execute)
    assert calls[2:5] == [(1, ch, 9) for ch in allocation.ORDER[1:]]
    second = {ch: n for cycle, ch, n in calls if cycle == 2}
    assert sum(second.values()) == 16 and second["defect"] > second["watcher"]
    assert read(args.root / "allocations/002.json")["rounds"] == second
    allocation.run(args, execute)
    assert len(calls) == 9


def test_freeze_or_no_new_model_never_spins_and_other_commands_keep_default_paths(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "records")
    for freeze in (True, False):
        args = Namespace(action="run", cycles=5, rounds=3, root=tmp_path / "runs", freeze=freeze)
        requests = []
        allocation.run(args, requests.append)
        assert [r.character for r in requests] == list(allocation.ORDER)
        assert all(r.cycles == 1 for r in requests)
    args = Namespace(action="verify", root=None)
    requests = []
    allocation.run(args, requests.append)
    assert all(r.action == "verify" and r.root is None for r in requests)
    assert allocation.default_root("watcher").name == "heart-learning"
    assert allocation.default_root("ironclad").name == "heart-learning-ironclad"
