"""Guard the paired A20H evidence and the independent Neow runs."""

import csv
import json

import pytest

from scripts.ascension_replay import replay
from scripts.verify_silent_shield import DATA, case, records, summary
from stsbot.a20.environment import Runs


def test_paired_shield_evidence():
    with (DATA / "paired.csv").open(encoding="utf8") as f:
        rows = [
            {k: int(v) if v and v.isdecimal() else v or None for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    assert len({r["game_seed"] for r in rows}) == len(rows) == 252
    report = json.loads((DATA / "summary.json").read_bytes())
    assert summary(rows) == report["all"]
    final = summary([r for r in rows if r["cohort"] == "final"])
    assert final == report["final"]
    assert final["starts"] == 60
    assert (final["control"]["heart_reached"], final["shield"]["heart_reached"]) == (18, 28)
    assert final["paired_hp_delta"] > 5
    assert (final["control"]["heart_killed"], final["shield"]["heart_killed"]) == (1, 2)
    cases = json.loads((DATA / "cases.json").read_bytes())
    expected = {
        (r["seed"], r["index"])
        for r in rows
        if r["control_heart_killed"] or r["shield_heart_killed"]
    }
    assert len(cases) == len(expected) == 13
    assert {(c["seed"], c["index"]) for c in cases} == expected
    assert sum(c["control"]["outcome"] == "VICTORY" for c in cases) == 9
    assert sum(c["shield"]["outcome"] == "VICTORY" for c in cases) == 10


@pytest.mark.parametrize(
    "cohort,index,hp", [("final", 4521, 17), ("final", 20522, 14), ("deck", 3938, 22)]
)
def test_live_shield_victory_matches_checkpoint(cohort, index, hp):
    (live,) = records(DATA / f"live{index}.jsonl.gz")
    saved = next(r for r in records(DATA / f"{cohort}.jsonl.gz") if r["index"] == index)
    for key in ("game_seed", "actions", "shield_plans", "heart_plans"):
        assert live[key] == saved[key]
    assert replay(live)["heart_killed"] and live["hp"] == hp
    cases = json.loads((DATA / "cases.json").read_bytes())
    expected = next(r for r in cases if r["index"] == index and r["cohort"] == cohort)
    assert case(saved, Runs(1, 2026, character="silent").schema) == expected["shield"]
