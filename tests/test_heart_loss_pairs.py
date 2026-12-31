import numpy as np
import pytest

from scripts.heart_learning import fit, loss_pairs


def test_auxiliary_labels_exclude_solved_and_impossible_fights():
    cases = {s: {"losses": [[1]], "wins": {}, "status": "open"} for s in ("A", "B", "C", "D")}
    cases["A"]["wins"]["baseline"] = [0]
    cases["B"]["status"] = "death"
    history = [
        {"seed": "C", "wins": {"single": [0]}},
        {"seed": "D", "wins": {}, "losses": [[2]], "public": {"moves": [3], "stats": {"win": 0}}},
    ]
    assert loss_pairs.unresolved(cases, history) == {"D": [[1], [2], [3]]}
    history[-1]["public"]["stats"]["win"] = 1
    with pytest.raises(ValueError, match="Winning line"):
        loss_pairs.unresolved(cases, history)


def test_only_shared_post_fork_turns_and_the_final_decision_supply_evidence(monkeypatch):
    def inspect(entry, moves, won, *, last=False):
        assert not won
        value = moves[1]
        # Turn one is shared. The incomplete turn two observation is unusable.
        return {
            1: (0, np.array([value])),
            2: (2, None),
            **{
                t: (t + int(last), np.array([value * (1 + int(last))])) for t in range(3, 4 + value)
            },
        }

    monkeypatch.setattr(loss_pairs.teacher, "inspect_line", inspect)
    labels = loss_pairs.differences(None, "seed", [[4, 0], [4, 1], [4, 2], [4, 0]])
    assert labels == {
        "seed": "seed",
        "end_turns": [3, 4, 5],
        "pairs": [[3, [[0, 2.0]]], [3, [[0, 4.0]]]],
    }


def test_auxiliary_objective_has_no_votes_in_held_out_accuracy():
    actual = [{"seed": str(i), "pairs": [[2, [[0, 5.0]]]]} for i in range(5)]
    negative = [{"seed": "extra", "pairs": [[2, [[0, -10.0]]]]}]
    measured = fit.compare_penalties(actual, grid=[1.0])
    trial = fit.compare_penalties(actual, grid=[1.0], supplement=(negative, 0.25))
    assert measured["pairs"] == trial["pairs"] == measured["fights"] == trial["fights"] == 5
    assert trial["choices"][0]["accuracy"] == 1
    assert trial["choices"][0]["loss"] > measured["choices"][0]["loss"]
    for invalid in [(actual, 0.25), (negative, 0), (negative, 1.5)]:
        with pytest.raises(ValueError, match="independent"):
            fit.compare_penalties(actual, grid=[1.0], supplement=invalid)
