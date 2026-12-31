import pytest
from replay_checks import assert_same_cards

from scripts.heart_learning import audit, battles, ledger, routes, silent_teacher, trials
from scripts.heart_learning.files import read


def test_specialist_requires_sparse_evidence_and_new_cases_after_a_success():
    base = {"focus": None, "penalty": 2, "search": {"width": 3}, "endings": True}
    history = [
        {
            "round": i,
            "dev": {"net": 0, "candidate": {"nodes": 20 - i}},
            "proposal": dict(base, **({"extend_dev": {}} if i in (1, 4) else {})),
        }
        for i in range(8)
    ]
    cases = {str(i): {"wins": {}, "losses": [[0]]} for i in range(16)}
    assert silent_teacher.propose(cases, history[:-1]) is None
    first = silent_teacher.propose(cases, history)
    assert first["parent"] == 7 and first["seeds"] == list(cases)
    assert first["endings"] and first["evidence"]["paired_fights"] == 0
    assert trials.no_new_examples(first, [{"labels": []}])
    assert not trials.no_new_examples(first, [{"labels": [1]}])

    history.append(dict(history[-1], round=8, proposal=first, discoveries=1))
    assert silent_teacher.propose(cases, history) is None
    extra = {str(i): cases["0"] for i in range(16, 24)}
    assert silent_teacher.propose({**cases, **dict(list(extra.items())[:-1])}, history) is None
    cases.update(extra)
    assert silent_teacher.propose(cases, history)["seeds"] == list(extra)
    history[-1]["discoveries"] = 0
    assert silent_teacher.propose(cases, history) is None
    history[-1]["discoveries"] = 1
    cases.update({seed: {"wins": {"prior": [2]}, "losses": [[0]]} for seed in extra})
    assert silent_teacher.propose(cases, history) is None


def test_silent_contrasts_require_opposite_outcomes_and_a_new_winning_line():
    case = {"reference": {"moves": [2], "stats": {"win": True}}, "wins": {"prior": [2]}}
    defeat = {"moves": [3], "win": False}
    victory = {"moves": [3], "win": True}
    assert silent_teacher.outcomes(case, defeat) == ({"public": [2]}, [[3]])
    assert silent_teacher.outcomes(case, victory) == ({}, [])
    case["reference"]["stats"]["win"] = False
    assert silent_teacher.outcomes(case, defeat) == ({}, [])
    assert silent_teacher.outcomes(case, victory) == ({"recorded": [3]}, [[2]])
    case["wins"] = {"previous": [3]}
    assert silent_teacher.outcomes(case, victory) == ({}, [])


def test_silent_specialist_discovers_a_replayable_win_on_a_training_loss():
    folder = ledger.RECORDS / "silent/study/rounds/017/supply"
    assert read(folder / "plan.json")["split"] == "train"
    cases = read(folder / "reference.jsonl.gz")
    case = next(r for r in cases if r["source"]["seed"] == "166367031422886145")
    assert not case["wins"] and not case["reference"]["stats"]["win"]
    battles.setup("silent")
    # The loss was recorded on another CPU, where a tie between two copies of Defend
    # may break differently. Infer it here, and accept no other change.
    control = battles.battles.play(battles.battles.entrance(case["source"])[0], None)
    baseline, recorded = case["source"]["baseline"], case["reference"]["moves"]
    before = baseline[: len(baseline) - len(recorded)]
    assert baseline == before + recorded
    assert_same_cards("silent", int(case["source"]["seed"]), before + control["moves"], baseline)
    assert not control["stats"]["win"]
    case["reference"] = control
    play = silent_teacher.observe(case)
    assert play["win"] and play["nodes"] > 0 and play["simulated_calls"] > 0
    row = silent_teacher.teach((case, play))
    assert silent_teacher.verify((case, row, False)) == case["source"]["seed"]
    assert audit.check_teacher((case["source"], row)) > 0
    assert audit.check_intervention((case["source"], row, None)) == row["seed"]
    counts = trials.teacher_counts([row])
    assert counts["discoveries"] == 1 and counts["silent_expert"]["wins"] == 1
    with pytest.raises(ValueError, match="entry or invalid cost"):
        silent_teacher.check_play(case, dict(play, input="different"))
    with pytest.raises(ValueError, match="outcome"):
        silent_teacher.check_play(case, dict(play, win=False))
    with pytest.raises(ValueError, match="contrast"):
        silent_teacher.verify((case, dict(row, losses=[]), False))


def test_previous_silent_policy_experiments_stay_out_of_learning_streams():
    streams = routes.prior_silent_panels()
    assert len(set(streams)) == len(streams) == 147456
