import json
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import watcher_fresh_advice as advice
from scripts.verify_watcher_fresh_advice import describe_switches, outcomes, proposals, summarize
from scripts.verify_watcher_lines import records


def test_after_first_disagreement_only_query_at_the_reference_state(monkeypatch):
    state = Mock(terminal="DEATH", truncated=False)
    moves = []

    def step(move):
        moves.append(move)
        return len(moves) == 3

    state.step.side_effect = step
    state.observation.side_effect = lambda: {
        "scalars": np.array([[56, 0, len(moves) + 1]]),
        "mask": np.ones((1, 12), dtype=bool),
    }
    public = {
        "continued": {"moves": [1, 2, 3], "stats": {"win": 0}},
        # No challenger continuation is available after the first disagreement.
        "wide": {"moves": [6]},
        "spread12": {"moves": [1, 7]},
        "spread24": {"moves": [1, 2, 3]},
    }
    seen = []

    def choose(method, obs, turn):
        seen.append((method, tuple(moves)))
        return 8 if method == "wide" else 9

    monkeypatch.setattr(
        advice.study, "s", {"floor": 0, "obs_overflow": 1, "turn": 2}, raising=False
    )
    monkeypatch.setattr(advice.study, "game", None, raising=False)
    monkeypatch.setattr(advice, "planner", lambda method: method)
    monkeypatch.setattr(advice, "restore", Mock())
    monkeypatch.setattr(advice, "choose", choose)
    entry = Mock()
    entry.copy.return_value = state
    turns, votes = advice.propose(entry, public)
    assert moves == turns == [1, 2, 3]
    assert seen == [("wide", (1,)), ("wide", (1, 2)), ("spread12", (1, 2))]
    assert votes == {"wide": [6, 8, 8], "spread12": [1, 7, 9], "spread24": [1, 2, 3]}


def test_votes_have_to_agree_on_the_same_move_at_the_same_step():
    reference = [1, 2, 1, 1]
    votes = {"wide": [1, 3, 4, 5], "spread12": [1, 4, 4, 5], "spread24": [1, 2, 2, 5]}
    chosen = proposals(reference, votes)
    assert chosen["wide"] == [(2, 3), (3, 4), (4, 5)]
    assert chosen["majority"] == [(3, 4), (4, 5)]
    assert chosen["unanimous"] == [(4, 5)]
    assert advice.nominated(reference, votes) == [(1, 3), (1, 4), (2, 2), (2, 4), (3, 5)]
    for changed in ([1], [1, True, 1, 1], [1, 1, 1, -1]):
        with pytest.raises(ValueError):
            proposals(reference, dict(votes, wide=changed))
    with pytest.raises(ValueError, match="planners"):
        proposals(reference, {"wide": [1, 2, 3, 4]})


def test_every_proposal_has_an_outcome_and_first_controls_are_not_repeated():
    ref = [1, 3]
    votes = {"wide": [2, 0], "spread12": [2, 3], "spread24": [1, 3]}
    first = {"step": 1, "action": 2, "win": 1, "prior": "Strike", "alternative": "Bite"}
    later = {"step": 2, "action": 0, "win": 0, "prior": "Defend", "alternative": "END_TURN"}
    other = dict(later, action=4, alternative="Vault", win=1)
    row = {"turns": [1, 1], "proposals": votes, "extra": [later]}
    assert outcomes(ref, row, [first], None) == {(1, 2): first, (2, 0): later}
    for bad in ([], [first, later], [later, other]):
        with pytest.raises(ValueError):
            outcomes(ref, dict(row, extra=bad), [first], None)
    del row["extra"]
    branches = outcomes(ref, row, None, [first, later, other])
    choices = describe_switches(row, ref, branches)
    assert choices[0]["suggested_by"] == ["wide", "spread12"]
    assert choices[0]["occurrence"] == {"wide": 1, "spread12": 1, "majority": 1}
    assert choices[1]["occurrence"] == {"wide": 2}
    assert not choices[1]["wins"]
    assert choices[2]["wins"] and choices[2]["suggested_by"] == []


def test_advice_reproduces_frozen_first_disagreements_and_all_timing_bounds():
    root = advice.PLAN.parent
    rows = records(root / "advice.jsonl.gz")
    result = summarize(root, rows)
    assert result == json.loads((root / "advice.json").read_text(encoding="utf8"))
    first = json.loads((root / "first.json").read_text(encoding="utf8"))
    for method in advice.METHODS:
        assert result["comparison"][method]["1"] == first["comparison"][method]
    stats = result["total"]
    assert stats["cases"] == 372 and stats["decisions"] == 9097
    assert stats["extra_controls"] == 142
    assert stats["winning_actions"] == 651 and stats["winning_decisions"] == 393
    assert stats["one_change_wins"] == len(result["cases"]) == 57
    assert stats["first_union"] == 9 and stats["hindsight"] == 32
    assert result["missed"] == {
        "cases": 40,
        "live_top_two": 15,
        "live_below_two": 7,
        "all_missing": 11,
        "no_survivor_with_loss_scores": 7,
    }
    assert result["coverage"]["any"] == {
        "proposals": 1668,
        "winning_actions": 30,
        "winning_decisions": 29,
        "rescued": 17,
        "public": 10,
        "retrospective": 7,
    }
    hits = {row["seed"] for row in result["cases"] if row["matched"]}
    assert len(hits) == 17 and "16418718387598451480" not in hits
    for series in result["comparison"].values():
        for rule in series.values():
            assert set(rule["gains"]) <= hits
            assert set(rule["losses"]) <= first["controls"].keys()
            assert rule["wins"] == 15 + rule["gained"] - rule["lost"]
    second = result["comparison"]["spread24"]["2"]
    assert (second["wins"], second["gained"], second["lost"]) == (17, 7, 5)
    broken = dict(rows)
    broken.pop(next(iter(broken)))
    with pytest.raises(ValueError, match="cohort"):
        summarize(root, broken)
