import sys
from contextlib import nullcontext

import pytest

from scripts import silent_ascent_eval as runner
from scripts import silent_wave_report as report


def outcomes(wins, n=256):
    return [
        {"game_seed": str(i), "act": 4 if i < wins else 3, "outcome": "DEATH"} for i in range(n)
    ]


@pytest.mark.parametrize(
    ("victories", "through", "expected"),
    [
        ([143], 2, [0]),
        ([144, 143], 3, [0, 1]),
        ([256, 256], 1, [0, 1]),
    ],
)
def test_ladder_checks_each_level_and_respects_a_stop(monkeypatch, victories, through, expected):
    levels = []

    def evaluate(pool, args, weights, level, arm, **kwargs):
        levels.append(level)
        assert arm == "climb-wave7_rescue_spear"
        assert (args.seed, args.episodes) == (5123, 256)
        return [dict(row, floor=55, heart_killed=0) for row in outcomes(victories[level])]

    monkeypatch.setattr(
        sys,
        "argv",
        ["test", "wave7_rescue_spear", "--seed", "5123", "--ladder", "--through", str(through)],
    )
    monkeypatch.setattr(runner, "bundle_students", lambda folder: None)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda **kwargs: nullcontext())
    monkeypatch.setattr(runner.credit, "evaluate", evaluate)
    runner.main()
    assert levels == expected


@pytest.mark.parametrize(
    "argv",
    [["wave6", "--through", "1"], ["wave6_tempo_spear", "--ladder"], ["wave4", "--ladder"]],
)
def test_no_implicit_ladder_or_unsupported_policies(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["test", *argv])
    with pytest.raises(SystemExit):
        runner.main()


def test_report_refuses_a_skipped_level_on_the_same_seed(monkeypatch, tmp_path):
    levels = []

    def panel(root, arm, level, seed, episodes, weights):
        levels.append(level)
        assert (root, arm, seed, episodes) == (tmp_path, "climb-wave6_spear", 16, 256)
        return outcomes(256 if level == 0 else 143)

    monkeypatch.setattr(report, "panel", panel)
    with pytest.raises(ValueError, match="A1 did not qualify"):
        report.ladder_level(tmp_path, 16, 256, "wave6", 2, spear=True)
    assert levels == [0, 1]


def test_report_cannot_promote_after_a_small_perfect_sample(monkeypatch, tmp_path):
    def panel(root, arm, level, seed, episodes, weights):
        assert arm == "climb-wave7_rescue"
        return outcomes(255, 255)

    monkeypatch.setattr(report, "panel", panel)
    with pytest.raises(ValueError, match="A0 did not qualify"):
        report.ladder_level(tmp_path, 16, 255, "wave7_rescue", 1)
