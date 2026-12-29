from collections import Counter

import pytest
from sts_env import EVAL_BIT

from scripts.heart_learning import panels, release
from scripts.heart_learning.files import digest, read, write
from scripts.heart_learning.metrics import summarize
from scripts.heart_learning.trials import cached, directory
from stsbot.a20.heart_value import PRIOR, Search, ValueModel


def pair(seed, control, candidate):
    def arm(win):
        return {
            "stats": {
                "win": int(win),
                "end_turn": 7,
                "hp4": 28,
                "boss4": 500,
                "nodes": 200,
                "calls": 9,
                "fallback": 0,
                "seconds": 0.12,
            }
        }

    return {"seed": str(seed), "index": seed, "arms": [arm(control), arm(candidate)]}


def test_streams_check_actual_seed_aliases_and_repeat_panels():
    spec = {role: dict(panels.plan("watcher", role), n=4) for role in ("validation", "final")}
    cases = panels.seeds(spec["final"])
    panels.check_splits("watcher", ["1"], ["2"], [spec], historical=False)
    with pytest.raises(ValueError, match="Repeated"):
        panels.check_splits("watcher", [str(cases[-1] ^ EVAL_BIT)], [], [spec], historical=False)
    with pytest.raises(ValueError, match="Repeated"):
        panels.check_splits("watcher", [], [], [spec, spec], historical=False)
    with pytest.raises(ValueError, match="role"):
        panels.check_splits(
            "watcher", [], [], [dict(spec, final=spec["validation"])], historical=False
        )
    with pytest.raises(ValueError, match="model"):
        panels.seeds(dict(spec["final"], model_sha256="wrong"))
    assert panels.plan("watcher", "final", 2)["master"] != spec["final"]["master"]


def test_unfiltered_neow_counts_and_resume(tmp_path, monkeypatch):
    spec = dict(panels.plan("watcher", "validation"), n=6, block=4)
    generated = []

    def generate(spec, device, group, start, **kwargs):
        generated.append(start)
        for i, seed in reversed(list(enumerate(group, start))):
            row = {"index": i, "steps": 2, "outcome": "DEATH", "floor": [1, 20, 55, 56, 51, 57][i]}
            if row["floor"] >= 56:
                row.update(seed=str(seed), baseline=[0, 1])
            if row["floor"] == 57:
                row.update(outcome="VICTORY")
            yield row

    monkeypatch.setattr(panels, "generate", generate)
    cases, stats = panels.collect(tmp_path, spec, "cpu")
    assert [c["index"] for c in cases] == [3, 5]
    assert stats["n"] == 6 and stats["calls"] == 12
    assert stats["reached"] == {"17": 5, "34": 4, "50": 4, "51": 4, "55": 3, "56": 2}
    assert panels.collect(tmp_path, spec, "cpu") == (cases, stats)
    assert generated == [0, 4]
    with pytest.raises(ValueError, match="changed"):
        panels.collect(tmp_path, dict(spec, master="10"), "cpu")
    write(tmp_path / "runs.jsonl.gz", [])
    with pytest.raises(ValueError):
        panels.collect(tmp_path, spec, "cpu")


@pytest.mark.parametrize(
    "gains,opened,active",
    [
        ((0, 9, 9), [], None),
        ((1, 0, 9), ["validation"], None),
        ((1, 1, 1), ["validation", "final"], None),
        ((1, 1, 9), ["validation", "final"], 0),
    ],
)
def test_sealed_pair_and_rejection_paths(tmp_path, monkeypatch, gains, opened, active):
    calls = []
    folder = tmp_path / "cycles/001"
    plans = {role: panels.plan("watcher", role) for role in ("validation", "final")}
    study = directory(tmp_path / "study", 0)
    model = ValueModel("watcher", PRIOR, Search()).export()
    write(study / "model.json", model)
    dev = [pair(1, False, gains[0])]
    write(study / "development.jsonl.gz", dev)
    history = [{"round": 0, "model": digest(model), "dev": summarize(dev)}]
    frozen = release.selection(tmp_path, history, 0, None, 1, plans)

    def measure(root, dest, lock, split, workers, device):
        assert read(dest / "selection.json") == lock == frozen
        calls.append(split)
        n = gains[1 if split == "validation" else 2]
        pairs = [pair(i, False, i < n) for i in range(10)]
        report = summarize(pairs, starts=plans[split]["n"])
        report.update(cohort={"reached": {"56": 10}}, pairs=digest(pairs))
        write(dest / split / "pairs.jsonl.gz", pairs)
        write(dest / split / "report.json", report)
        write(
            dest / split / "binding.json", {"selection": digest(frozen), "cohort": report["cohort"]}
        )
        return report

    monkeypatch.setattr(release, "measure", measure)
    decision = release.decide(tmp_path, folder, frozen, 1, "cpu")
    assert calls == opened and decision["active"] == active
    assert release.approved(tmp_path, "watcher", 1) == active
    with pytest.raises(ValueError, match="changed"):
        release.decide(tmp_path, folder, dict(frozen, candidate=100), 1, "cpu")
    assert calls == opened
    write(folder / "decision.json", dict(decision, promote=not decision["promote"]))
    with pytest.raises(ValueError, match="promotion"):
        release.approved(tmp_path, "watcher", 1)


def test_older_checkpoint_and_rejected_candidate_cannot_be_retired_by_a_tie(tmp_path):
    root = tmp_path / "study"
    scores = [
        [pair(1, False, True), pair(2, False, False)],
        [pair(1, False, False), pair(2, False, True)],
    ]
    history = []
    for i, pairs in enumerate(scores):
        record = ValueModel("watcher", PRIOR, Search(width=4 + i)).export()
        write(directory(root, i) / "development.jsonl.gz", pairs)
        write(directory(root, i) / "model.json", record)
        history.append({"round": i, "dev": summarize(pairs), "model": digest(record)})
    frozen = release.selection(tmp_path, history, 1, 0, 2, {})
    assert frozen["dev"]["gained"] == frozen["dev"]["lost"] == 1
    assert not release.decide(tmp_path, tmp_path / "test", frozen, 1, "cpu")["promote"]
    assert release.selection(tmp_path, history + [history[0]], 2, 0, 2, {}) is None


def test_single_writer_can_resume_after_exception(tmp_path):
    calls = Counter()
    with (
        pytest.raises(RuntimeError, match="Another writer"),
        release.single_writer(tmp_path),
        release.single_writer(tmp_path),
    ):
        calls["duplicate"] += 1
    with release.single_writer(tmp_path):
        calls["resume"] += 1
    assert calls == {"resume": 1}


def test_resume_only_the_identical_completed_blocks(tmp_path):
    class Inline:
        map = staticmethod(map)

    visits = []

    def evaluate(i):
        visits.append(i)
        if i == 3 and visits.count(3) == 1:
            raise RuntimeError("interrupted")
        return i * i

    with pytest.raises(RuntimeError, match="interrupted"):
        cached(Inline, evaluate, [0, 1, 2, 3], tmp_path, group=2)
    assert cached(Inline, evaluate, [0, 1, 2, 3], tmp_path, group=2) == [0, 1, 4, 9]
    assert visits == [0, 1, 2, 3, 2, 3]
    assert cached(Inline, evaluate, [0, 1, 2, 4], tmp_path, group=2) == [0, 1, 4, 16]
    assert visits[-2:] == [2, 4]
