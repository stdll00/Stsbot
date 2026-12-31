import json
from copy import deepcopy
from typing import ClassVar

import numpy as np
import pytest

from scripts import verify_watcher_pairs as audit
from scripts import watcher_lines as study
from scripts import watcher_pairs as search
from scripts.verify_watcher_lines import DATA, records


class TinyFight:
    """Action 1 exposes new choices. Action 2 at the start is an immediate loss."""

    legal: ClassVar = {(): [0, 1, 2], (0,): [0, 1], (1,): [0, 2, 3], (1, 3): [4]}
    truncated = False
    terminal = None

    def __init__(self, moves=()):
        self.moves = moves

    def copy(self):
        return TinyFight(self.moves)

    def observation(self):
        mask = np.zeros((1, 5), dtype=bool)
        mask[0, self.legal[self.moves]] = True
        return {
            "mask": mask,
            "scalars": np.zeros((1, 1), dtype=int),
            "monsters": np.array([[[800 if not self.moves else 600 - self.moves[0]]]]),
        }

    def step(self, move):
        assert move in self.legal[self.moves]
        self.moves = (*self.moves, move)
        if self.moves in self.legal:
            return False
        self.terminal = "VICTORY" if self.moves == (1, 2) else "DEATH"
        return True


@pytest.fixture
def example(monkeypatch):
    monkeypatch.setattr(study, "s", {"obs_overflow": 0}, raising=False)
    monkeypatch.setattr(study, "enemy_hp", 0, raising=False)
    monkeypatch.setattr(study, "entrance", lambda source: TinyFight())

    def play(state, *, public, later):
        assert public and later
        moves = []
        while True:
            moves.append(state.legal[state.moves][0])
            if state.step(moves[-1]):
                return moves, {}

    monkeypatch.setattr(study, "play", play)
    case = search.Case(
        "fresh",
        {"seed": "11"},
        "guided",
        [0, 0],
        [
            {"step": 1, "action": 1, "win": 0, "tail": [0]},
            {"step": 1, "action": 2, "win": 0, "tail": []},
            {"step": 2, "action": 1, "win": 0, "tail": []},
        ],
    )
    row = {
        "seed": case.seed,
        "panel": case.panel,
        "stage": case.stage,
        "changes": [
            {"step": 1, "action": 1, "replies": [[2, 2, 1, []], [2, 3, 0, [4]]]},
            {"step": 1, "action": 2, "replies": []},
            {"step": 2, "action": 1, "replies": []},
        ],
    }
    return case, row


def test_second_change_is_taken_from_the_actual_changed_fight(example, monkeypatch):
    case, row = example

    def move(entry, line, i, action, *, keep_losses):
        assert line == [1, 0] and i == 1 and keep_losses
        return {"win": int(action == 2), "tail": [] if action == 2 else [4]}

    monkeypatch.setattr(search, "one_move", move)
    results = [(case.seed, search.second_changes(TinyFight(), case, i)) for i in range(3)]
    assert list(search.combine([case], results)) == [row]
    verdict = audit.verify_case(case, row, recompute=True)
    assert verdict["min_heart"] == {"original": 600, "one": 599, "two": 0}
    assert verdict["improving_pair"] == [1, 1, 2, 2]
    assert (verdict["first"], verdict["pairs"], verdict["wins"]) == (3, 2, [[1, 1, 2, 2]])
    with pytest.raises(ValueError, match="Incomplete"):
        list(search.combine([case], results[:2]))


def test_reject_missing_or_extra_changes_and_wrong_tails(example):
    case, row = example
    original = row["changes"]
    with pytest.raises(ValueError, match="first changes"):
        audit.verify_case(case, dict(row, changes=original[:-1]))
    for faulty, reason in [
        ([], "Missing second"),
        ([[2, 0, 0, []]], "reordered"),
        ([[2, 2, 0, []]], "terminal outcome"),
        ([[2, 2, 1, [4]]], "termination"),
        ([[2, 2, 1, []], [2, 3, 0, []]], "Unfinished"),
        ([[2, 2, 1, []], [2, 3, 0, [1]]], "Illegal"),
        (original[0]["replies"] * 2, "Unexpected second"),
    ]:
        changed = deepcopy(row)
        changed["changes"][0]["replies"] = faulty
        with pytest.raises(ValueError, match=reason):
            audit.verify_case(case, changed)
    bad = deepcopy(case)
    bad.singles[0]["action"] = 0
    with pytest.raises(ValueError, match="different first action"):
        search.after_first(bad, 0)
    with pytest.raises(ValueError, match="single-change study"):
        audit.verify_case(bad, row)


def test_only_live_decisions_lower_the_minimum_on_losing_lines(example, monkeypatch):
    case, row = example
    step = TinyFight.step
    observe = TinyFight.observation

    def lose(ep, move):
        done = step(ep, move)
        if done:
            ep.terminal = "DEATH"
        return done

    def after_change(ep):
        obs = observe(ep)
        if ep.moves == (1, 3):
            obs["monsters"][0, 0, 0] = 70
        return obs

    monkeypatch.setattr(TinyFight, "step", lose)
    row["changes"][0]["replies"][0][2] = 0
    unchanged = audit.verify_case(case, row, recompute=True)
    assert unchanged["min_heart"] == {"original": 600, "one": 599, "two": 599}
    assert unchanged["improving_pair"] is None
    monkeypatch.setattr(TinyFight, "observation", after_change)
    result = audit.verify_case(case, row, recompute=True)
    assert result["min_heart"] == {"original": 600, "one": 599, "two": 70}
    assert result["improving_pair"] == [1, 1, 2, 3]
    assert result["wins"] == []
    row["changes"][0]["replies"][1][-1] = []
    with pytest.raises(ValueError, match="public continuation after second"):
        audit.verify_case(case, row, recompute=True)


def test_cached_groups_are_tied_to_the_original_and_first_change(example, tmp_path, monkeypatch):
    case, row = example
    tasks = list(search.tasks([case], tmp_path))
    assert len(tasks) == 3
    monkeypatch.setattr(search, "inputs", {case.seed: (TinyFight(), case)}, raising=False)
    path = tasks[0][-1]
    search.store(path, row["changes"][0])
    assert search.solve(tasks[0]) == (case.seed, row["changes"][0])
    bad = deepcopy(case)
    bad.singles[0]["tail"] = [2]
    assert path.parent != search.cache_folder(tmp_path, bad)
    search.store(path, row["changes"][1])
    with pytest.raises(ValueError, match="Mismatched"):
        search.solve(tasks[0])


def test_partial_record_covers_every_reply_in_the_finished_battles():
    report = json.loads((DATA / "pairs-partial.json").read_text(encoding="utf8"))
    rows = records(DATA / "pairs-partial.jsonl.gz")
    games = {case.seed: case for case in search.cases(False)}
    assert not report["complete"]
    assert rows.keys() | set(report["pending"]) == games.keys()
    assert not rows.keys() & set(report["pending"])
    assert [r["seed"] for r in report["cases"]] == list(rows)
    for result in report["cases"]:
        groups, case = rows[result["seed"]]["changes"], games[result["seed"]]
        for g, r in zip(groups, case.singles, strict=True):
            assert (g["step"], g["action"]) == (r["step"], r["action"])
            assert all(s > r["step"] and not w for s, _, w, _ in g["replies"])
        assert sum(len(g["replies"]) for g in groups) == result["pairs"]
        assert not result["wins"] and result["min_heart"]["two"] > 0
    assert sum(r["pairs"] for r in report["cases"]) == 31732
