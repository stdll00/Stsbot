from collections import Counter
from concurrent.futures import Future

import pytest
from sts_env import EVAL_BIT, eval_seed, train_seed

from scripts.heart_learning import (
    cohorts,
    controls,
    files,
    ledger,
    panels,
    public_check,
    release,
    stances,
    summary,
    trials,
)
from scripts.heart_learning.files import digest, read, write
from scripts.heart_learning.metrics import summarize
from scripts.heart_learning.trials import cached, directory
from stsbot.a20 import heart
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


def test_three_policy_summary_separates_no_entrance_and_no_kill():
    # The final control and both main arms have to play from the same entrance.
    pairs = [pair(i, bool(i & 1), bool(i & 4)) for i in range(8)]
    controls = [
        dict(row, arms=[pair(i, bool(i & 2), False)["arms"][0]]) for i, row in enumerate(pairs)
    ]
    report = summary.final_overlap(pairs, controls, 13)
    counts = report["winners_at_heart"]
    assert report["not_reached"] == 5 and sum(counts.values()) == 8
    assert len(counts) == 8 and set(counts.values()) == {1}
    assert counts["none"] == counts["incumbent+untrained+candidate"] == 1
    compare = report["untrained_vs_incumbent"]
    assert compare["gained"] == compare["lost"] == 2
    assert compare["net"] == 0 and compare["p"] == 1.0
    controls[0]["arms"][0]["stats"]["win"] = 1
    changed = summary.final_overlap(pairs, controls, 13)["untrained_vs_incumbent"]
    assert changed["gained"] == 3 and changed["delta_pp"] == pytest.approx(100 / 13)
    with pytest.raises(ValueError, match="Mismatched"):
        summary.final_overlap(pairs, controls[::-1], 13)
    with pytest.raises(ValueError, match="Duplicate"):
        summary.final_overlap(pairs * 2, controls * 2, 16)


@pytest.mark.parametrize("training", [False, True])
def test_training_and_evaluation_episode_queues_replay_their_own_stream(training):
    def first(obs, screen):
        return int(obs["mask"].argmax())

    row = heart.run(9143841, 0, first, training=training)
    expected = train_seed(9143841, 0, 0) if training else eval_seed(9143841, 0)
    assert row["game_seed"] == int(expected)
    assert ("seed_stream" in row) == training
    assert heart.replay(row)["game_seed"] == row["game_seed"]


def test_streams_check_actual_seed_aliases_and_repeat_panels():
    spec = {role: dict(panels.plan("watcher", role), n=4) for role in ("validation", "final")}
    cases = panels.seeds(spec["final"])
    panels.check_splits("watcher", ["1"], ["2"], [spec], historical=False)
    with pytest.raises(ValueError, match="Repeated"):
        panels.check_splits("watcher", [str(cases[-1] ^ EVAL_BIT)], [], [spec], historical=False)
    with pytest.raises(ValueError, match="Repeated"):
        panels.check_splits("watcher", [], [], [spec, spec], historical=False)
    training = dict(panels.plan("watcher", "train", 2), n=4)
    assert all(not s & EVAL_BIT for s in panels.seeds(training))
    assert all(s & EVAL_BIT for s in cases)
    with pytest.raises(ValueError, match="Repeated"):
        panels.check_splits(
            "watcher", [], [], [spec], historical=False, additions=[training, training]
        )
    with pytest.raises(ValueError, match="Unmarked"):
        panels.seeds(dict(spec["final"], split="train"))
    with pytest.raises(ValueError, match="training stream"):
        panels.check_splits("watcher", [], [], [], historical=False, additions=[spec["final"]])
    extra = dict(panels.plan("watcher", "dev", 2), n=4)
    panels.check_splits("watcher", [], [], [spec], historical=False, extensions=[extra])
    with pytest.raises(ValueError, match="Repeated"):
        panels.check_splits(
            "watcher",
            [],
            [],
            [spec],
            historical=False,
            extensions=[dict(spec["validation"], split="dev")],
        )
    with pytest.raises(ValueError, match="development stream"):
        panels.check_splits("watcher", [], [], [], historical=False, extensions=[training])
    with pytest.raises(ValueError, match="role"):
        panels.check_splits(
            "watcher", [], [], [dict(spec, final=spec["validation"])], historical=False
        )
    with pytest.raises(ValueError, match="model"):
        panels.seeds(dict(spec["final"], model_sha256="wrong"))
    assert panels.plan("watcher", "final", 2)["master"] != spec["final"]["master"]


def test_new_character_training_keeps_reserved_evaluations_out(monkeypatch):
    specs = {k: panels.plan("ironclad", k) for k in ("train", "dev")}
    monkeypatch.setattr(panels, "RESERVED", {int(specs["dev"]["master"]): 1})
    with pytest.raises(ValueError, match="reserved evaluation"):
        panels.check_splits("ironclad", [], [], [])
    seen = set()
    panels.reserve(seen, [panels.seeds(specs["dev"])[0] ^ EVAL_BIT])
    with pytest.raises(ValueError, match="reserved evaluation"):
        panels.check_reserved(seen)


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


def test_ironclad_resumes_the_exact_unfinished_suffix_and_keeps_worker_time(tmp_path, monkeypatch):
    spec = dict(panels.plan("ironclad", "train"), n=4, block=4)
    seeds = panels.seeds(spec)
    path = tmp_path / "private.jsonl.gz"
    calls = []

    def play(plan, group, start):
        assert plan == spec
        calls.append((start, group))
        for i in range(start, start + len(group)):
            if len(calls) == 1 and i == 2:
                raise RuntimeError("interrupt during start 2")
            yield {"index": i, "floor": 1, "steps": 1, "outcome": "DEATH"}

    monkeypatch.setattr(panels, "ironclad", play)
    with pytest.raises(RuntimeError, match="interrupt"):
        panels.independent_starts(spec, seeds, 0, path)
    header, *rows = read(path)
    assert [row["index"] for row in rows] == [0, 1]
    with pytest.raises(ValueError, match="checkpoint"):
        panels.independent_starts(spec, seeds[::-1], 0, path)
    write(path, [header, rows[0], dict(rows[1], floor=99)])
    with pytest.raises(ValueError, match="checkpoint"):
        panels.independent_starts(spec, seeds, 0, path)
    write(path, [dict(header, seconds=50), *rows])
    start, complete, seconds = panels.independent_starts(spec, seeds, 0, path)
    assert start == 0 and seconds >= 50
    assert [r["index"] for r in complete] == list(range(4))
    assert calls == [(0, seeds), (2, seeds[2:])]


def test_independent_ironclad_blocks_commit_out_of_order_and_resume(tmp_path, monkeypatch):
    spec = dict(panels.plan("ironclad", "train"), n=5, block=2)
    generated = []

    def ironclad(spec, group, start):
        generated.append(start)
        assert group == panels.seeds(spec)[start : start + len(group)]
        for i in range(start, start + len(group)):
            yield {"index": i, "steps": i + 1, "floor": 1, "outcome": "DEATH"}

    class Interrupted:
        def submit(self, function, task):
            future = Future()
            if task[2] == 2:
                future.set_exception(RuntimeError("interrupted"))
            else:
                future.set_result(function(task))
            return future

    monkeypatch.setattr(panels, "ironclad", ironclad)
    monkeypatch.setattr(panels, "as_completed", reversed)
    with pytest.raises(RuntimeError, match="interrupted"):
        panels.stage(tmp_path, spec, "cpu", pool=Interrupted())
    saved = read(tmp_path / "elapsed.json")
    assert not (tmp_path / "runs.jsonl.gz").exists()
    generated.clear()
    cases, costs = panels.collect(tmp_path, spec, "cpu")
    # Worker 0 had finished even though the interruption prevented the
    # coordinator from consuming its result. Its completed games survive.
    assert generated == [2]
    assert [r["index"] for r in read(tmp_path / "runs.jsonl.gz")] == list(range(5))
    assert cases == [] and costs["n"] == 5 and costs["calls"] == 15
    assert (
        costs["seconds"] >= saved["seconds"] and costs["worker_seconds"] >= saved["worker_seconds"]
    )
    assert panels.collect(tmp_path, spec, "cpu", pool=Interrupted()) == (cases, costs)
    assert generated == [2]


def test_incomplete_ironclad_block_never_becomes_a_resume_point(tmp_path, monkeypatch):
    spec = dict(panels.plan("ironclad", "dev"), n=2, block=2)
    monkeypatch.setattr(panels, "ironclad", lambda *args: [{"index": 0}])
    with pytest.raises(ValueError, match="Incomplete Neow"):
        panels.stage(tmp_path, spec, "cpu")
    assert not list(tmp_path.rglob("*.jsonl.gz"))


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
    path = folder / "public-check.json"
    check = {"selection": digest(frozen), "seconds": 2.0}
    write(path, check)
    decision = release.decide(tmp_path, folder, frozen, 1, "cpu")
    assert calls == opened and decision["active"] == active
    assert decision["public_check"] == digest(check)
    assert release.approved(tmp_path, "watcher", 1) == active
    write(path, dict(check, seconds=3.0))
    with pytest.raises(ValueError, match="changed public check"):
        release.approved(tmp_path, "watcher", 1)
    path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        release.approved(tmp_path, "watcher", 1)
    write(path, check)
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


def test_fresh_root_cannot_claim_a_used_pair_for_different_policies(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "CLAIMS", tmp_path / "unique-panels")
    frozen = {
        "attempt": 1,
        "models": [None, {"weights": {"hp": 1}}],
        "plans": {"validation": {"character": "watcher"}, "final": {"master": "123"}},
    }
    with release.claim(frozen):
        pass
    with release.claim({**frozen, "different_timing": True}):
        pass
    other = {**frozen, "models": [None, {"weights": {"hp": 2}}]}
    with pytest.raises(ValueError, match="input changed"), release.claim(other):
        pass


def test_two_release_cycles_pass_the_verified_model_forward_and_resume(tmp_path, monkeypatch):
    """Simulate outcomes to exercise the release state machine, never as performance data."""
    monkeypatch.setattr(release, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(panels, "check_splits", lambda *args, **kwargs: None)
    history = []
    attempted = []
    opened = []

    def run(root, train, dev, character, **params):
        index = len(history)
        assert params["rounds"] == index + 1
        attempted.append(index)
        model = ValueModel(character, PRIOR, Search(samples=2 + index)).export()
        path = directory(root, index)
        write(path / "model.json", model)
        pairs = [pair(i, False, i <= index) for i in range(3)]
        write(path / "development.jsonl.gz", pairs)
        history.append({"round": index, "model": digest(model), "dev": summarize(pairs)})
        return history

    def measure(root, folder, frozen, split, workers, device):
        attempt = frozen["attempt"]
        assert read(folder / "selection.json") == frozen
        assert frozen["incumbent"] == (None if attempt == 1 else 0)
        assert frozen["models"][0] == release.model(root, frozen["incumbent"])
        opened.append((attempt, split, frozen["plans"][split]["master"]))
        cases = [pair(i, False, attempt == 1) for i in range(12)]
        stats = summarize(cases, starts=frozen["plans"][split]["n"])
        stats.update(pairs=digest(cases), cohort={"reached": {"56": 12}})
        write(folder / split / "pairs.jsonl.gz", cases)
        write(
            folder / split / "binding.json",
            {"selection": digest(frozen), "cohort": stats["cohort"]},
        )
        write(folder / split / "report.json", stats)
        return stats

    monkeypatch.setattr(release.trials, "run", run)
    monkeypatch.setattr(release, "measure", measure)
    monkeypatch.setattr(public_check, "ensure", lambda *args: None)
    params = {"rounds": 1, "cycles": 2, "batch": 3, "workers": 1, "device": "cpu"}
    after = []

    def compare(attempt):
        assert read(tmp_path / "registry.json")["cycle"] >= attempt
        if not controls.pending(tmp_path, attempt):
            return
        after.append(attempt)
        folder = tmp_path / f"cycles/{attempt:03d}"
        write(folder / "controls/development/report.json", {})
        if len(after) == 1:
            raise RuntimeError("Interrupted secondary comparison")
        write(folder / "controls/validation/report.json", {})
        write(folder / "interventions/retention.jsonl.gz", [])
        if attempt == 1:
            assert controls.pending(tmp_path, attempt)
            write(folder / "controls/final/report.json", {})
        assert not controls.pending(tmp_path, attempt)

    params["after_decision"] = compare
    with pytest.raises(RuntimeError, match="Interrupted secondary"):
        release.campaign(tmp_path, "watcher", {}, {}, **params)
    assert release.approved(tmp_path, "watcher", 1) == 0
    for _ in range(2):
        assert release.campaign(tmp_path, "watcher", {}, {}, **params) == 0
        assert release.approved(tmp_path, "watcher", 2) == 0
    assert after == [1, 1, 2]
    assert attempted == [0, 1]
    assert [(attempt, split) for attempt, split, _ in opened] == [
        (1, "validation"),
        (1, "final"),
        (2, "validation"),
    ]
    assert len({master for _, _, master in opened}) == 3
    registered = read(tmp_path / "registry.json")
    assert registered["cycle"] == 2 and registered["round"] == 0
    assert registered["model"] == release.model(tmp_path, 0)
    with pytest.raises(ValueError, match="roll back"):
        release.campaign(tmp_path, "watcher", {}, {}, **{**params, "cycles": 1})


def test_freeze_is_resumable_and_never_starts_a_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(panels, "check_splits", lambda *args: None)
    model = ValueModel("watcher", PRIOR, Search()).export()
    source = directory(tmp_path / "study", 0)
    write(source / "model.json", model)
    dev = [pair(4, False, True)]
    dev[0]["arms"][0]["moves"] = [1, 2]
    dev[0]["arms"][1]["moves"] = [1, 3]
    write(source / "proposal.json", {})
    write(source / "development.jsonl.gz", dev)
    history = [{"round": 0, "model": digest(model), "dev": summarize(dev)}]
    requested = []

    def run(*args, **kwargs):
        requested.append(kwargs["rounds"])
        return history

    monkeypatch.setattr(release.trials, "run", run)
    monkeypatch.setattr(release, "measure", lambda *args: pytest.fail("opened panel during freeze"))
    inputs = {"4": {"source": {"seed": "4", "index": 4}}}
    checks = []

    def assess(sample, frozen):
        assert read(tmp_path / "cycles/001/selection.json") == frozen
        checks.append(sample)
        return {
            "selection": digest(frozen),
            "shuffles": list(public_check.SHUFFLES),
            "positions": [
                {"seed": "4", "step": 2, "action": 3, "calls": 4, "nodes": 32, "fallbacks": 0}
            ],
            "seconds": 0.25,
        }

    monkeypatch.setattr(public_check, "assess", assess)
    for budget in (1, 9):
        release.campaign(
            tmp_path,
            "watcher",
            {},
            inputs,
            cycles=1,
            rounds=budget,
            batch=1,
            workers=1,
            device="cpu",
            freeze=True,
            after_decision=lambda _: pytest.fail("called secondary comparison during freeze"),
        )
    assert requested == [1, 1]
    assert checks == [[(inputs["4"]["source"], [1, 3], 1)]]
    assert read(tmp_path / "cycles/001/selection.json")["models"] == [None, model]
    path = tmp_path / "cycles/001/public-check.json"
    probe = read(path)
    probe["positions"][0]["action"] = 2
    write(path, probe)
    with pytest.raises(ValueError, match="public check position"):
        release.campaign(
            tmp_path, "watcher", {}, inputs, cycles=1, rounds=1, batch=1, workers=1, device="cpu"
        )
    assert not (tmp_path / "registry.json").exists()
    assert not (tmp_path / "validation").exists()
    assert not (tmp_path / "final").exists()


def test_staged_prefix_stays_closed_until_requested(tmp_path, monkeypatch):
    spec = dict(panels.plan("watcher", "validation"), n=1, block=1)
    rows = [{"index": 0, "steps": 2, "floor": 1, "outcome": "DEATH"}]
    monkeypatch.setattr(panels, "generate", lambda *args, **kwargs: iter(rows))
    panels.stage(tmp_path, spec, "cpu")
    assert not (tmp_path / "cohort.json").exists()
    monkeypatch.setattr(panels, "generate", lambda *args, **kwargs: pytest.fail("rerolled"))
    assert panels.collect(tmp_path, spec, "cpu")[1]["n"] == 1


def test_pending_audit_does_not_open_or_accept_an_unearned_final_panel(tmp_path):
    write(tmp_path / "final/runs.jsonl.gz", [{"do_not_read": True}])
    frozen = {"dev": {"net": 1}}
    assert release.checked_reports(tmp_path, frozen) == {"validation": None, "final": None}
    write(tmp_path / "final/report.json", {"net": 1})
    with pytest.raises(ValueError, match="prior gain"):
        release.checked_reports(tmp_path, frozen)


def test_fresh_training_supply_is_recovered_without_generating_or_reading_holdouts(
    tmp_path, monkeypatch
):
    spec = dict(panels.plan("watcher", "train", 2), n=2, block=2)
    seed = str(panels.seeds(spec)[1])
    calls = []

    def plan(character, split, index):
        assert (character, split, index) == ("watcher", "train", 2)
        return spec

    def generate(spec, device, group, start, **kwargs):
        calls.append(start)
        yield {"index": 0, "steps": 2, "floor": 1, "outcome": "DEATH"}
        yield {
            "index": 1,
            "steps": 2,
            "floor": 56,
            "seed": seed,
            "baseline": [0, 1],
            "outcome": "DEATH",
        }

    def harvest(source):
        return {"source": source, "wins": {"recorded": [1]}, "losses": [[0]], "status": "win"}

    class Inline:
        def map(self, function, jobs):
            return map(function, jobs)

    monkeypatch.setattr(panels, "plan", plan)
    monkeypatch.setattr(panels, "generate", generate)
    monkeypatch.setattr(cohorts, "harvest", harvest)
    parent = {
        "round": 0,
        "dev": {"net": 0, "candidate": {"nodes": 1}},
        "proposal": {"search": Search().export(), "penalty": 1.0, "focus": None},
    }
    history = [parent]
    proposals = []
    for device in ("cpu", None):
        cases = {}
        proposals.append(
            cohorts.replenish(
                tmp_path, Inline(), {}, cases, {}, "watcher", history, set(), 1, device=device
            )
        )
        assert list(cases) == [seed]
    assert proposals[0] == proposals[1]
    assert proposals[0]["seeds"] == [seed] and proposals[0]["bootstrap"]
    assert calls == [0]
    assert cohorts.additions([*history, {"proposal": proposals[0]}]) == [spec]


def test_empty_refill_is_accounted_for_and_cannot_get_stuck_on_the_same_stream(
    tmp_path, monkeypatch
):
    specs = {i: dict(panels.plan("watcher", "train", i), n=1, block=1) for i in (2, 3)}
    monkeypatch.setattr(panels, "plan", lambda character, split, index: specs[index])
    generated = []

    def generate(spec, device, group, start, **kwargs):
        generated.append(group)
        yield {"index": 0, "steps": 1, "floor": 1, "outcome": "DEATH"}

    monkeypatch.setattr(panels, "generate", generate)

    class Inline:
        def map(self, function, jobs):
            assert not jobs
            return iter(())

    parent = ValueModel("watcher", PRIOR, Search(advice=7.0), {}).export()
    pairs = [pair(19, False, False)]
    dev = {"19": {"source": {"seed": "19", "index": 19}}}
    incumbent = {"19": pairs[0]["arms"][0]}
    original = {
        "round": 0,
        "dev": summarize(pairs),
        "development": digest(pairs),
        "model": digest(parent),
        "proposal": {"search": parent["search"], "penalty": 1.0, "focus": None},
    }
    write(directory(tmp_path, 0) / "model.json", parent)
    write(directory(tmp_path, 0) / "development.jsonl.gz", pairs)
    history = [original]
    for i in (1, 2):
        folder = directory(tmp_path, i)
        args = (folder, Inline(), {}, {}, {}, "watcher", history, set(), 8)
        proposal = cohorts.replenish(*args, device="cpu")
        assert proposal == cohorts.replenish(*args)
        assert proposal["supply"] == specs[i + 1] and proposal["empty_supply"]
        assert not trials.learns_actions(proposal)
        assert summary.refill(folder / "supply")["cohort_decisions"] == 1
        result = trials.run_trial(
            tmp_path, Inline(), {}, dev, "watcher", history, [], proposal, incumbent
        )
        assert result["fit_seconds"] == 0 and result["reused_from"] == 0
        history.append(result)
    assert len(generated) == 2 and generated[0] != generated[1]
    assert release.next_target(tmp_path, 1, 1) == 4
    assert release.next_target(tmp_path, 1, 3) == 4
    assert release.next_target(tmp_path, 0, 1) == 1
    assert release.selection(tmp_path, history, 1, None, 2, {}) is None


def test_no_new_policy_advances_to_fresh_data_with_a_finite_budget(tmp_path, monkeypatch):
    study = tmp_path / "study"
    original = ValueModel("silent", PRIOR, Search()).export()
    history = [{"round": 0, "model": digest(original)}]
    targets = []

    def develop(root, train, dev, character, *, rounds, plans):
        assert root == study and character == "silent" and len(plans) == 2
        targets.append(rounds)
        for i in range(len(history), rounds):
            record = original if i < 4 else ValueModel("silent", PRIOR, Search(samples=5)).export()
            rows = [pair(19, False, i == 4)]
            result = {
                "round": i,
                "model": digest(record),
                "dev": summarize(rows),
                **({"reused_from": 0} if i < 4 else {}),
            }
            folder = directory(root, i)
            write(folder / "model.json", record)
            write(folder / "development.jsonl.gz", rows)
            write(folder / "result.json", result)
            history.append(result)
        return history

    monkeypatch.setattr(trials, "run", develop)
    plans = [{"validation": {"character": "silent"}}] * 2
    args = (tmp_path, {}, {}, 1, None, plans)
    assert release.advance(*args, rounds=1, empty_windows=2) is None
    assert targets == [2, 3] and not (tmp_path / "cycles").exists()
    chosen = release.advance(*args, rounds=1, empty_windows=2)
    assert targets == [2, 3, 4, 5] and chosen["candidate"] == 4
    assert chosen["attempt"] == 2 and chosen["dev"]["net"] == 1
    path = tmp_path / "cycles/002/selection.json"
    write(path, chosen)
    assert release.advance(*args, rounds=8, empty_windows=3) == chosen
    assert targets[-1] == 5
    write(path, dict(chosen, candidate=2))
    with pytest.raises(ValueError, match="pending selection"):
        release.advance(*args, rounds=1, empty_windows=2)


def test_small_budget_does_not_choose_from_part_of_a_recheck(tmp_path, monkeypatch):
    calls = []

    def develop(root, *args, rounds, plans):
        calls.append(rounds)
        return [
            {
                "round": i,
                "model": str(i % 5),
                "dev": {"net": 1},
                "proposal": (
                    {"saturation": {"rounds": list(range(5)), "position": i - 5}} if i >= 5 else {}
                ),
            }
            for i in range(rounds)
        ]

    monkeypatch.setattr(trials, "run", develop)
    args = (tmp_path, {}, {}, 5, None, [{"validation": {"character": "ironclad"}}])
    assert release.advance(*args, rounds=1, empty_windows=1) is None
    assert calls == [6, 10]


def test_perfect_ironclad_models_are_rechecked_together_only_on_new_starts(tmp_path):
    root = tmp_path / "study"
    history = []
    older = [pair(19, False, True), pair(20, True, True)]
    dev = {r["seed"]: {"source": {"seed": r["seed"], "index": r["index"]}} for r in older}
    for i in range(5):
        policy = ValueModel("ironclad", PRIOR, Search(width=4 + i, advice=5), {}).export()
        folder = directory(root, i)
        write(folder / "model.json", policy)
        write(folder / "development.jsonl.gz", older)
        result = {
            "round": i,
            "dev": summarize(older),
            "model": digest(policy),
            "development": digest(older),
            "proposal": {"search": policy["search"], "penalty": 1, "focus": None},
        }
        write(folder / "result.json", result)
        history.append(result)
    assert cohorts.development_trial("ironclad", dev, history[:-1]) is None
    assert cohorts.development_trial("ironclad", dev, history[:-1] + [history[0]]) is None
    different = dict(history[0], dev=summarize([pair(19, False, True), pair(20, False, False)]))
    assert cohorts.development_trial("ironclad", dev, [different, *history[1:]]) is None
    assert cohorts.development_trial("ironclad", {**dev, "99": {}}, history) is None

    new = pair(23, False, True)
    incumbent = {r["seed"]: r["arms"][0] for r in (*older, new)}
    played = []

    class Inline:
        def map(self, function, jobs):
            for source, models in jobs:
                assert function is trials.battles.compare
                assert source == dev["23"]["source"] and len(models) == 1
                width = models[0]["search"]["width"]
                played.append(width)
                yield dict(new, arms=[new["arms"][int(width == 6)]])

    for i in range(5):
        proposal = cohorts.development_trial("ironclad", dev, history)
        assert proposal["parent"] == i and proposal["saturation"]["position"] == i
        assert not trials.learns_actions(proposal) and not proposal["seeds"]
        if i == 0:
            assert proposal["extend_dev"] == panels.plan("ironclad", "dev", 2)
            dev["23"] = {"source": {"seed": "23", "index": 23}}
        else:
            assert "extend_dev" not in proposal
        with pytest.raises(ValueError, match="teacher"):
            trials.no_new_examples(proposal, [{}])
        result = trials.run_trial(
            root, Inline(), {}, dev, "ironclad", history, [], proposal, incumbent
        )
        assert result["model"] == history[i]["model"]
        assert result["extended_from"] == i and result["fit_seconds"] == 0
        assert result["dev"]["entrances"] == 3
        assert trials.review(root, history, result)["net"] == result["incremental_kills"]
        history.append(result)
        if i < 4:
            assert release.selection(tmp_path, history, 0, None, 1, {}) is None

    assert played == [4, 5, 6, 7, 8]
    assert cohorts.development_trial("ironclad", dev, history) is None
    assert release.next_target(root, 5, 1) == 11
    assert release.selection(tmp_path, history, 5, None, 2, {}) is None
    chosen = release.selection(tmp_path, history, 0, None, 1, {})
    assert chosen["candidate"] == 7 and chosen["dev"]["net"] == 2
    # One earlier policy is already the default. Its original study covered
    # only two entrances, so this comparison must use its expanded record.
    assert release.selection(tmp_path, history, 1, 0, 2, {})["dev"]["net"] == 1
    with pytest.raises(ValueError, match="Missing expanded"):
        release.development(tmp_path, 7, 4, through=8)
    path = directory(root, 5) / "development.jsonl.gz"
    write(path, [pair(19, False, False), *read(path)[1:]])
    with pytest.raises(ValueError, match="prefix"):
        release.selection(tmp_path, history, 1, 0, 2, {})


def test_sparse_development_extension_preserves_previous_scores_and_training(tmp_path):
    root = tmp_path / "study"
    record = ValueModel("silent", PRIOR, Search(advice=7.0), {}).export()
    older = [pair(19, False, False)]
    history = [
        {
            "round": i,
            "model": digest(record),
            "dev": summarize(older),
            "development": digest(older),
            "single_changes": 0,
            "double_changes": int(i == 2),
            "proposal": {
                "search": record["search"],
                "penalty": 1.0,
                "focus": None,
                **({"supply": {}} if i == 0 else {}),
            },
        }
        for i in range(5)
    ]
    for i in range(len(history)):
        write(directory(root, i) / "model.json", record)
        write(directory(root, i) / "development.jsonl.gz", older)
    dev = {"19": {"source": {"seed": "19", "index": 19}}}
    assert cohorts.development_trial("silent", dev, history[:-1]) is None
    assert cohorts.development_trial("watcher", dev, history) is None
    assert cohorts.development_trial("silent", dict.fromkeys(range(8)), history) is None
    proposal = cohorts.development_trial("silent", dev, history)
    assert proposal["parent"] == 2
    assert proposal["extend_dev"] == panels.plan("silent", "dev", 2)
    assert not trials.learns_actions(proposal)
    with pytest.raises(ValueError, match="teacher"):
        trials.no_new_examples(proposal, [{}])
    new = pair(23, False, True)
    dev["23"] = {"source": {"seed": "23", "index": 23}}
    incumbent = {r["seed"]: r["arms"][0] for r in (*older, new)}

    class Inline:
        def __init__(self):
            self.calls = []

        def map(self, function, jobs):
            if not jobs:
                return iter(())
            assert function is trials.battles.compare
            self.calls.extend(jobs)
            return iter([dict(new, arms=[new["arms"][1]])])

    pool = Inline()
    evidence = []
    result = trials.run_trial(root, pool, {}, dev, "silent", history, evidence, proposal, incumbent)
    assert not evidence and pool.calls == [(dev["23"]["source"], [record])]
    assert "reused_from" not in result and result["extended_from"] == 0
    assert result["dev"]["entrances"] == 2 and result["dev"]["net"] == 1
    assert result["fit_seconds"] == 0 and result["model"] == digest(record)
    history.append(result)
    assert cohorts.development_trial("silent", dev, history) is None
    tie = dict(result, dev=summarize([*older, pair(23, False, False)]))
    assert trials.leader([*history[:-1], tie]) is tie
    assert read(directory(root, 5) / "development.jsonl.gz") == [*older, new]
    assert release.selection(tmp_path, history, 5, None, 2, {})["candidate"] == 5
    assert release.selection(tmp_path, history, 5, 0, 2, {}) is None
    for changed in ([], [new, *older], [dict(older[0], index=23)], [pair(19, True, False)]):
        with pytest.raises(ValueError, match="Development prefix"):
            trials.check_development(changed, dev, incumbent)
    with pytest.raises(ValueError, match="Development prefix"):
        trials.check_development([dict(older[0], index=23)], dev, incumbent, prefix=True)
    write(directory(root, 5) / "development.jsonl.gz", [*older, pair(23, False, False)])
    with pytest.raises(ValueError, match="scores changed"):
        trials.public_scores(root, root, pool, dev, incumbent, history, record, None)
    history[0]["dev"] = summarize([pair(19, False, True)])
    assert cohorts.development_trial("silent", dev, history[:-1]) is None
    assert release.selection(tmp_path, history, 5, None, 2, {}) is None


def test_defect_rechecks_all_positive_contenders_after_tied_rescues():
    dev = dict.fromkeys(range(12))
    history = []
    for i, wins in enumerate((0, 1, 2, 2, 2, 2, 2)):
        scores = summarize([pair(j, False, j < wins) for j in dev])
        scores["candidate"]["nodes"] = 10 - i
        history.append(
            {
                "round": i,
                "model": str(i),
                "dev": scores,
                "proposal": {"search": {}, "penalty": 1, "focus": None},
                "single_changes": int(i == 3),
                "double_changes": int(i == 4),
            }
        )

    def proposal(rows):
        return cohorts.development_trial("defect", dev, rows)

    assert proposal(history[:-1]) is None
    assert proposal(history[:-1] + [history[-2]]) is None
    for i, key in ((3, "single_changes"), (4, "double_changes")):
        changed = history.copy()
        changed[i] = dict(changed[i], **{key: 0})
        assert proposal(changed) is None
    assert cohorts.development_trial("silent", dev, history) is None
    assert cohorts.development_trial("defect", dict.fromkeys(range(17)), history) is None
    for i, parent in enumerate(range(6, 0, -1)):
        job = proposal(history)
        group = job["saturation"]
        assert group["tied"] == [6, 5, 4, 3, 2] and group["kills"] == 2
        assert group["rounds"] == [6, 5, 4, 3, 2, 1] and group["position"] == i
        assert job["parent"] == parent and not job["seeds"]
        if i == 0:
            assert job["extend_dev"] == panels.plan("defect", "dev", 2)
            dev.update(dict.fromkeys(range(32)))
        else:
            assert "extend_dev" not in job
        history.append(dict(history[parent], round=len(history), proposal=job))
        assert release.rechecking(history[-1]) is (parent != 1)
    assert proposal(history) is None
    assert proposal(history + [history[3]]) is None


def test_sparse_development_retry_needs_new_teacher_examples_and_training_cohorts():
    dev = dict.fromkeys(range(6))
    history = [
        {
            "round": i,
            "dev": summarize([pair(1, False, False)]),
            "proposal": {"search": {}, "penalty": 1.0, "focus": None},
        }
        for i in range(7)
    ]
    history[0]["double_changes"] = 1
    history[1]["proposal"]["extend_dev"] = panels.plan("silent", "dev", 2)
    history[2]["proposal"]["supply"] = {}
    history[3]["new_pairs"] = 2
    assert cohorts.development_trial("silent", dev, history) is None
    history[4]["proposal"]["supply"] = {}
    assert cohorts.development_trial("silent", dev, history[:-1]) is None
    assert cohorts.development_trial("silent", dev, history)["parent"] == 3
    history[3]["new_pairs"] = 0
    assert cohorts.development_trial("silent", dev, history) is None
    history[5]["single_changes"] = 1
    proposal = cohorts.development_trial("silent", dev, history)
    assert proposal["parent"] == 5
    assert proposal["evidence"]["supplies"] == [2, 4]
    assert proposal["evidence"]["new_examples"] == [5]
    assert proposal["extend_dev"] == panels.plan("silent", "dev", 3)
    history[6]["dev"] = summarize([pair(1, True, False)])
    assert cohorts.development_trial("silent", dev, history) is None
    latest = {"round": 7, "proposal": proposal, "dev": summarize([pair(1, False, False)])}
    latest["dev"]["candidate"]["nodes"] *= 10
    assert trials.leader([*history, latest]) is latest


def test_broaden_accumulates_entrances_and_checks_every_earlier_start(tmp_path, monkeypatch):
    first, second, third = (panels.plan("defect", "dev", i) for i in (1, 2, 3))
    history = [{"round": 0, "proposal": {"extend_dev": second}}]
    initial = {"11": {}}
    dev = {**initial, "22": {}}
    groups = {first["master"]: [11, 12], second["master"]: [22, 23], third["master"]: [33, 34]}
    monkeypatch.setattr(panels, "seeds", lambda spec: groups.get(spec["master"], []))
    monkeypatch.setattr(panels, "check_reserved", lambda _: None)
    source = {"seed": "33"}
    monkeypatch.setattr(panels, "inspect", lambda path, spec: ([source], {"n": 2}))
    write(tmp_path / "extra-dev/cohort.json", {"n": 2})
    write(tmp_path / "extra-dev/reference.jsonl.gz", [{"source": source, "reference": {}}])
    args = (tmp_path, None, {}, initial, dev, history)
    with pytest.raises(ValueError, match="Different development extension"):
        cohorts.broaden(*args, second)
    assert list(cohorts.broaden(*args, third)) == ["11", "22", "33"]
    assert list(dev) == ["11", "22"]
    groups[third["master"]][-1] = 23
    with pytest.raises(ValueError, match="Repeated game seed"):
        cohorts.broaden(*args, third)


def test_published_checkpoint_resumes_without_private_worker_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "records")
    root = tmp_path / "local"
    write(root / "campaign.json", {"character": "watcher"})
    write(root / "study/experiment.json", {"train": "hash"})
    folder = directory(root / "study", 0)
    for name in ("proposal", "model", "result", "lesson"):
        write(folder / f"{name}.json", {"name": name})
    for name in ("teacher", "development"):
        write(folder / f"{name}.jsonl.gz", [{"seed": "5"}])
    write(folder / "public/cache.jsonl.gz", [{"scratch": True}])
    write(root / "cycles/001/selection.json", {"through": 1})
    write(root / "cycles/001/decision.json", {"validation": digest(None), "final": digest(None)})
    write(root / "registry.json", {"character": "watcher", "cycle": 1, "completed_rounds": 1})
    ledger.export(root, "watcher")
    published = ledger.RECORDS / "watcher"
    assert not (published / "study/rounds/000/public").exists()
    assert not (published / "final").exists()
    working = tmp_path / "fresh"
    ledger.restore(working, "watcher")
    ledger.restore(working, "watcher")
    assert ledger.manifest(working) == ledger.check(published) == ledger.manifest(root)
    write(working / "study/rounds/000/model.json", {"weights": "incompatible"})
    with pytest.raises(ValueError, match="Conflicting"):
        ledger.restore(working, "watcher")
    write(published / "study/rounds/000/model.json", {"weights": "changed"})
    with pytest.raises(ValueError, match="manifest"):
        ledger.restore(tmp_path / "third", "watcher")


def test_record_resumes_interrupted_publication_only_for_identical_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "records")
    root, published = tmp_path / "source", ledger.RECORDS / "watcher"
    write(root / "study/experiment.json", {"character": "watcher"})
    for i in range(2):
        folder = directory(root / "study", i)
        for name in ("proposal", "model", "lesson", "result"):
            write(folder / f"{name}.json", {"trial": i})
        for name in ("teacher", "development"):
            write(folder / f"{name}.jsonl.gz", [{"seed": "5"}])
        write(root / "campaign.json", {"character": "watcher"})
        write(root / f"cycles/{i + 1:03}/selection.json", {"through": i + 1})
        write(
            root / f"cycles/{i + 1:03}/decision.json",
            {"validation": digest(None), "final": digest(None)},
        )
        write(
            root / "registry.json",
            {"character": "watcher", "cycle": i + 1, "completed_rounds": i + 1},
        )
        if i == 0:
            ledger.export(root, "watcher")
    with monkeypatch.context() as patch:

        def interrupt(path, data):
            if path.name == "manifest.json":
                raise InterruptedError
            write(path, data)

        patch.setattr(ledger, "write", interrupt)
        with pytest.raises(InterruptedError):
            ledger.export(root, "watcher")
    assert read(published / "registry.json")["cycle"] == 2
    with pytest.raises(ValueError, match="manifest"):
        ledger.restore(tmp_path / "new", "watcher")
    write(folder / "model.json", {"trial": 42})
    with pytest.raises(ValueError, match="manifest"):
        ledger.export(root, "watcher")
    write(folder / "model.json", {"trial": 1})
    old = directory(published / "study", 0) / "model.json"
    write(old, {"changed": True})
    with pytest.raises(ValueError, match="manifest"):
        ledger.export(root, "watcher")
    write(old, {"trial": 0})
    ledger.export(root, "watcher")
    assert not (root / "publication.json").exists()
    ledger.restore(tmp_path / "new", "watcher")
    assert ledger.manifest(tmp_path / "new") == ledger.manifest(root)


def test_pending_record_retains_development_without_declaring_a_promotion(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "RECORDS", tmp_path / "records")
    root = tmp_path / "working"
    write(root / "study/experiment.json", {"character": "watcher"})
    for i in range(2):
        folder = directory(root / "study", i)
        for name in ("proposal", "model", "result", "lesson"):
            write(folder / f"{name}.json", {"trial": i})
        for name in ("teacher", "development"):
            write(folder / f"{name}.jsonl.gz", [{"seed": "5"}])
    write(directory(root / "study", 2) / "proposal.json", {"incomplete": True})
    write(root / "campaign.json", {"character": "watcher"})
    write(root / "cycles/001/selection.json", {"through": 1})
    write(root / "final/runs.jsonl.gz", [{"unopened": True}])
    ledger.export(root, "watcher")
    fresh = tmp_path / "fresh"
    ledger.restore(fresh, "watcher")
    assert ledger.progress(fresh)[1] == 2
    assert not directory(fresh / "study", 2).is_dir()
    assert read(fresh / "cycles/001/selection.json") == {"through": 1}
    assert not (fresh / "registry.json").exists() and not (fresh / "final").exists()
    write(root / "cycles/001/decision.json", {"validation": digest(None), "final": digest(None)})
    state = {"character": "watcher", "cycle": 1, "completed_rounds": 1}
    write(root / "registry.json", state)
    ledger.export(root, "watcher")
    ledger.restore(fresh, "watcher")
    assert ledger.progress(fresh) == (state, 2)
    assert ledger.manifest(fresh) == ledger.manifest(root)
    (directory(fresh / "study", 1) / "result.json").unlink()
    with pytest.raises(ValueError, match="drop published"):
        ledger.export(fresh, "watcher")
    assert ledger.check(ledger.RECORDS / "watcher") == ledger.manifest(root)


def test_visible_warning_reuses_only_unaffected_games_of_an_otherwise_identical_model(tmp_path):
    search = Search(wrath_width=24)
    model = ValueModel("watcher", PRIOR, search).export()
    pairs = [pair(41, False, False), pair(42, False, False), pair(43, False, True)]
    folder = directory(tmp_path, 0)
    write(folder / "development.jsonl.gz", pairs)
    write(folder / "model.json", model)
    parent = {
        "round": 0,
        "proposal": {"search": search.export(), "penalty": 1.0},
        "incremental_kills": 1,
        "model": digest(model),
        "development": digest(pairs),
        "dev": summarize(pairs),
    }
    assert not stances.target([parent], "watcher")
    latest = dict(parent, proposal={"search": search.export()})
    history = [parent, dict(parent, proposal={"study_penalty": True}), latest]
    assert stances.target(history, "watcher") == parent
    assert not stances.target(history, "silent")
    lost = (False, 9, [0, 1, 2, 0], 2)
    new = (False, 9, [2, 0, 4, 0], 0)
    won = (True, 9, [0, 1, 2, 0], 1)
    assert stances.propose(parent, [lost, lost, won]) is None
    assert stances.propose(parent, [new, new]) is None
    proposal = stances.propose(parent, [lost, new, won])
    assert proposal["search"]["extra_stance"] == 0
    assert proposal["stance_coverage"]["affected"] == [1]
    assert not stances.target([*history, {"proposal": proposal}], "watcher")
    updated = dict(model, search=proposal["search"])
    with pytest.raises(ValueError, match="other changes"):
        stances.reusable(tmp_path, proposal, dict(updated, weights={}), history)
    dev = {r["seed"]: {"source": {"seed": r["seed"], "index": r["index"]}} for r in pairs}
    incumbent = {r["seed"]: r["arms"][0] for r in pairs}
    fresh = pair(42, False, True)

    class Inline:
        def map(self, function, jobs):
            assert jobs == [(dev["42"]["source"], [updated])]
            return iter([dict(fresh, arms=[fresh["arms"][1]])])

    records, costs = trials.public_scores(
        tmp_path,
        directory(tmp_path, 3),
        Inline(),
        dev,
        incumbent,
        [parent],
        updated,
        None,
        proposal=proposal,
    )
    assert records == [pairs[0], fresh, pairs[2]]
    assert costs["unchanged_games"] == {
        "round": 0,
        "entrances": 2,
        "calls": 18,
        "nodes": 400,
        "inference_seconds": 0.24,
    }


def test_untrained_comparison_uses_the_same_cases_in_order():
    pairs = [pair(42, True, True), pair(43, False, False)]
    control = [dict(r, arms=[r["arms"][0]]) for r in pairs]
    assert controls.match(control, pairs) == pairs
    with pytest.raises(ValueError, match="untrained"):
        controls.match(control[::-1], pairs)
    with pytest.raises(ValueError):
        controls.match(control[:1], pairs)


def test_untrained_extension_reuses_only_the_exact_development_prefix(tmp_path, monkeypatch):
    pairs = [pair(42, False, True), pair(43, False, False)]
    cases = [{"index": r["index"], "seed": r["seed"]} for r in pairs]
    rows = [dict(r, arms=[r["arms"][0]]) for r in pairs]
    model = ValueModel("silent", PRIOR, Search()).export()
    policy = controls.untrained(model)
    frozen = {"models": [None, model]}
    old = tmp_path / "001/controls/development"
    write(old / "control.json", {"model": policy, "sources": digest(cases[:1])})
    write(old / "predictions.jsonl.gz", rows[:1])
    write(old / "report.json", summarize(pairs[:1]))
    dest = tmp_path / "002/controls/development"
    assert not controls.development_prefix(dest, {}, cases, 1)
    with pytest.raises(ValueError, match="sources"):
        controls.development_prefix(dest, policy, cases[::-1], 1)
    for split in ("validation", "final"):
        with pytest.raises(ValueError, match="earlier development"):
            controls.development_prefix(dest.with_name(split), policy, cases, 1)
    with pytest.raises(ValueError, match="earlier development"):
        controls.development_prefix(dest, policy, cases, 2)

    class Inline:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, function, jobs):
            assert jobs == [(cases[1], [policy])]
            return iter(rows[1:])

    monkeypatch.setattr(controls.battles, "executor", Inline)
    assert controls.sample(dest, policy, cases, 1, previous=1) == rows
    matched, report = controls.check(dest, frozen, cases, pairs, None)
    assert matched == pairs
    assert report["reused"] == {"cycle": 1, "entrances": 1}
    write(dest / "predictions.jsonl.gz", [dict(rows[0], arms=[pairs[0]["arms"][1]]), rows[1]])
    with pytest.raises(ValueError, match="prefix"):
        controls.check(dest, frozen, cases, pairs, None)


def test_summary_keeps_start_exposure_and_conditional_rates_distinct():
    stats = summarize([pair(1, False, True), pair(2, False, False)], starts=100)
    stats["cohort"] = {"reached": {"17": 70, "56": 2}, "calls": 2000, "seconds": 10}
    result = summary.outcomes(stats)
    assert result["reach_rates"] == {"17": 0.7, "56": 0.02}
    assert result["candidate"]["per_start"] == 0.01
    assert result["candidate"]["per_entrance"] == 0.5
    assert result["candidate"]["turn4_per_entrance"] == 1.0
    assert result["net"] == 1 and result["delta_pp"] == 1
    assert summary.outcomes(summarize([], starts=100))["candidate"]["per_entrance"] is None
    development = summarize([pair(1, False, True), pair(2, False, False)])
    conditional = summary.outcomes(development)
    all_starts = summary.outcomes(development, development_starts=100)
    assert conditional["candidate"]["per_start"] is None
    assert all_starts["candidate"]["per_start"] == 0.01
    assert conditional["candidate"]["per_entrance"] == all_starts["candidate"]["per_entrance"]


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


def test_interrupted_work_retains_completed_time_and_excludes_downtime(tmp_path, monkeypatch):
    class Inline:
        map = staticmethod(map)

    wall = 0
    monkeypatch.setattr(files, "perf_counter", lambda: wall)
    trial = tmp_path / "timer.json"

    def evaluate(i):
        nonlocal wall
        wall += 1
        if i == 2 and wall < 100:
            raise RuntimeError("interrupted")
        return i

    jobs = list(range(6))
    with pytest.raises(RuntimeError, match="interrupted"):
        cached(Inline, evaluate, jobs, tmp_path, group=2, timer=files.Elapsed(trial))
    assert read(trial) == {"seconds": 2, "done": False}
    wall += 500
    timer = files.Elapsed(trial)
    assert cached(Inline, evaluate, jobs, tmp_path, group=2, timer=timer) == jobs
    assert timer.checkpoint(done=True) == 6
    restarted = files.Elapsed(trial)
    wall += 500
    assert restarted.checkpoint(done=True) == 6


def test_resume_uses_completed_fit_only_for_identical_evidence(tmp_path, monkeypatch):
    parent = ValueModel("watcher", PRIOR, Search()).export()
    proposal = {
        "search": Search(samples=5).export(),
        "fixed_state_weights": True,
        "focus": None,
        "penalty": 1,
    }
    args = (tmp_path, "watcher", proposal, [], parent, None, None)
    result = trials.fitted(*args)
    assert result[0]["search"]["samples"] == 5
    monkeypatch.setattr(trials, "fit", lambda *a, **kw: pytest.fail("fit was repeated"))
    assert trials.fitted(*args) == result
    proposal["penalty"] = 2
    with pytest.raises(ValueError, match="fit checkpoint"):
        trials.fitted(*args)
    proposal["penalty"] = 1
    write(tmp_path / "model.json", parent)
    with pytest.raises(ValueError, match="fit checkpoint"):
        trials.fitted(*args)
