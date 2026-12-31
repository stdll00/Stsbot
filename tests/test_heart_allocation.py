from argparse import Namespace

import pytest
from sts_env import EVAL_BIT

from scripts.heart_learning import allocation, ledger, streams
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


def test_extension_charges_only_the_new_starts_and_decisions(tmp_path):
    write(tmp_path / "registry.json", {"cycle": 3})
    write(tmp_path / "dev/cohort.json", {"n": 200})
    for i in (1, 2, 3):
        write(tmp_path / f"cycles/{i:03d}/selection.json", {"through": i})
        arm = {"nodes": i * 1000, "calls": i * 45, "inference_seconds": i * 10}
        write(
            tmp_path / f"study/rounds/{i - 1:03d}/result.json",
            {
                "incremental_kills": int(i == 2),
                "search_seconds": 0,
                "fit_seconds": 0,
                "dev": {"candidate": arm},
                **({"extended_from": 0} if i == 2 else {}),
            },
        )
    extra = tmp_path / "study/rounds/001/extra-dev"
    write(
        extra / "cohort.json", {"n": 200, "seconds": 9, "worker_seconds": 16, "reached": {"56": 1}}
    )
    write(extra / "reference.jsonl.gz", [{"reference": {"stats": {"seconds": 4, "calls": 8}}}])
    first, second, third = [allocation.feedback(tmp_path, "silent", i) for i in (1, 2, 3)]
    assert first["development_starts"] == 200 and first["seconds"] == 10
    assert second["development_starts"] == third["development_starts"] == 400
    assert second["candidate_nodes"] == 1000 and second["candidate_calls"] == 45
    assert second["development_extension_seconds"] == 20
    assert second["seconds"] == 30 and second["gain_per_start_hour"] == 0.3
    extended = extra.parent / "result.json"
    write(extended, dict(read(extended), proposal={"saturation": {"position": 0}}))
    rechecked = allocation.feedback(tmp_path, "ironclad", 2)
    assert rechecked["seconds"] == 30 and rechecked["additional_kills"] == 0
    assert third["seconds"] == 30 and "development_extension_seconds" not in third
    path = tmp_path / "study/rounds/002/result.json"
    unchanged = {"round": 1, "entrances": 1, "calls": 50, "nodes": 1500, "inference_seconds": 17}
    write(path, dict(read(path), unchanged_games=unchanged, diagnosis_seconds=1.5))
    partial = allocation.feedback(tmp_path, "silent", 3)
    assert partial["seconds"] == 14.5
    assert partial["candidate_nodes"] == 1500 and partial["candidate_calls"] == 85


def test_four_character_campaign_resumes_frozen_allocation_and_skips_completed_studies(
    tmp_path, monkeypatch
):
    inspected = []
    monkeypatch.setattr(streams, "check", lambda roots, cycle: inspected.append((roots, cycle)))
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
    assert [cycle for _, cycle in inspected] == [1, 1, 2]
    assert all(set(roots) == set(allocation.ORDER) for roots, _ in inspected)


def test_freeze_or_no_new_model_never_spins_and_other_commands_keep_default_paths(
    tmp_path, monkeypatch
):
    inspected = []
    monkeypatch.setattr(streams, "check", lambda roots, cycle: inspected.append(cycle))
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "records")
    for freeze in (True, False):
        args = Namespace(action="run", cycles=5, rounds=3, root=tmp_path / "runs", freeze=freeze)
        requests = []
        allocation.run(args, requests.append)
        assert [r.character for r in requests] == list(allocation.ORDER)
        assert all(r.cycles == 1 for r in requests)
    args = Namespace(action="verify", root=None, cycles=2)
    requests = []
    allocation.run(args, requests.append)
    assert all(r.action == "verify" and r.root is None for r in requests)
    assert allocation.default_root("watcher").name == "heart-learning"
    assert allocation.default_root("ironclad").name == "heart-learning-ironclad"
    assert inspected == [1, 1, 2]


def test_all_character_seed_check_ignores_evaluation_bit_and_does_not_open_results(tmp_path):
    with pytest.raises(ValueError, match="Repeated game seed"):
        streams.count_distinct([("train", ["45"]), ("final", [EVAL_BIT | 45])])
    with pytest.raises(ValueError, match="Positive"):
        streams.check({}, 0)
    root = tmp_path / "ironclad"
    for path in (
        "cycles/002/selection.json",
        "study/rounds/011/supply/plan.json",
        "study/rounds/013/supply/plan.json",
        "cycles/002/final/report.json",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("unopened")
    expected = {
        "train": 148 + 3 * 128,
        "dev": 2 * 128,
        "validation": 2 * 256,
        "final": 2 * 1024,
    }
    assert streams.check({"ironclad": root}, 1) == expected
    extension = root / "study/rounds/010/extra-dev/plan.json"
    extension.parent.mkdir(parents=True)
    extension.write_text("unopened")
    assert streams.check({"ironclad": root}, 1) == expected


def test_multiple_development_streams_are_checked_before_the_next_cycle(tmp_path, monkeypatch):
    for attempt in (13, 19):
        path = tmp_path / f"study/rounds/{attempt:03d}/extra-dev/plan.json"
        path.parent.mkdir(parents=True)
        path.write_text("unopened")
    monkeypatch.setattr(streams.panels, "seeds", lambda spec: [spec["master"]])
    monkeypatch.setattr(streams.cohorts, "saved", lambda _: [])
    groups = list(streams.groups({"defect": tmp_path}, 3))
    assert [seeds[0] for role, seeds in groups if role == "dev"] == [
        streams.panels.plan("defect", "dev", i)["master"] for i in range(1, 5)
    ]


def test_all_resumes_only_missing_controls_even_after_last_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(streams, "check", lambda *_: pytest.fail("new release scheduled"))
    args = Namespace(
        action="run", cycles=1, rounds=1, root=tmp_path / "work", freeze=False, with_controls=True
    )
    for character in allocation.ORDER:
        root = args.root / character
        write(root / "registry.json", {"cycle": 1})
        folder = root / "cycles/001"
        write(folder / "decision.json", {})
        write(folder / "controls/development/report.json", {})
        write(folder / "interventions/retention.jsonl.gz", [])
        if character == "defect":
            write(folder / "validation/report.json", {})
        # Staging a final cohort doesn't qualify it for a control.
        write(folder / "final/plan.json", {})
    calls = []

    def execute(child):
        calls.append((child.character, child.cycles, child.action))
        write(child.root / "cycles/001/controls/validation/report.json", {})

    for _ in range(2):
        allocation.run(args, execute)
    assert calls == [("defect", 1, "control")]
