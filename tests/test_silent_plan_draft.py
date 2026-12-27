import gzip
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.silent_plan_rewards import forks, summarize
from stsbot.a20.environment import Runs
from stsbot.a20.silent_draft import draft
from stsbot.a20.silent_plan_draft import PlanDraft, planned


def offer(*names, deck=None, boss="Champ", floor=24):
    return {
        "boss": boss,
        "floor": floor,
        "energy_master": 3,
        "counts": deck or {},
        "names": [*names, ""],
        "choices": [*range(121, 121 + len(names)), 240],
        "up": [0] * (len(names) + 1),
        "relics": [],
    }


def test_missing_answer_depends_on_the_announced_boss_and_damage_pattern():
    row = offer("Backflip", "PiercingWail", "Leg Sweep")
    assert draft(row, 121) == 121
    assert planned(row, 121) == 122
    assert planned(dict(row, boss="Automaton"), 121) == 123
    assert planned(dict(row, boss="Time Eater", floor=35), 121) == 122
    for boss, floor in (("Champ", 16), ("Automaton", 33), ("Time Eater", 33), ("Collector", 28)):
        control = dict(row, boss=boss, floor=floor)
        assert planned(control, 121) == draft(control, 121)
    for card in ("Wraith Form v2", "PiercingWail", "Malaise"):
        assert planned(dict(row, counts={card: 1}), 121) == 121


def test_retention_requires_a_timed_card_and_respects_pyramid_and_upgrade():
    row = offer("Backflip", "Well Laid Plans", "Well Laid Plans")
    row["up"][2] = 1
    assert planned(row, 121) == 121
    row["counts"]["PiercingWail"] = 1
    assert planned(row, 121) == 123
    assert planned(dict(row, boss="Automaton"), 121) == 121
    assert planned(dict(row, relics=["Runic Pyramid"]), 121) == 121
    row["counts"]["Well Laid Plans"] = 1
    assert planned(row, 121) == 121


def test_matching_damage_package_and_preservation_of_baseline_priorities():
    row = offer("Backflip", "Burst", "Accuracy", deck={"Catalyst": 1, "Blade Dance": 1})
    assert planned(row, 121) == 121
    row["counts"]["Blade Dance"] = 2
    assert planned(row, 121) == 123
    row["counts"]["Deadly Poison"] = 1
    assert planned(row, 121) == 122
    for card in ("Wraith Form v2", "After Image", "Footwork", "Catalyst", "Noxious Fumes"):
        row["names"][0] = card
        assert planned(row, 121) == 121
    assert planned(row, 999) == 999


def test_changed_offer_has_a_common_continuation_world_for_all_cards_and_skip():
    game = Runs(1, 0, character="silent", ascension=0)
    chooser = PlanDraft(game.schema)
    args = SimpleNamespace(offers=1, repeats=2, seed=721991)
    path = Path("experiments/silent-summit/fast-rest_draft_craft-a0-681235-1024.jsonl.gz")
    with gzip.open(path, "rt") as f:
        # The first changed reward in this calibration archive is on run 94.
        jobs = list(forks(args, game.schema, map(json.loads, islice(f, 94, 95))))
    world, _, row, _, _ = jobs[0]
    count = len(row["choices"])
    assert len(jobs) == 2 * count
    assert all(job[0] is world for job in jobs[:count])
    assert [job[1] for job in jobs[:count]] == row["choices"]
    assert len({w["seed"] for w in row["worlds"]}) == 2
    assert row["prior"] != row["chosen"]
    obs = {k: v[0].copy() for k, v in world.observation().items()}
    assert chooser.choose(obs, row["prior"]) == row["chosen"]
    obs["mask"][row["choices"][row["names"].index("")]] = 0
    assert chooser.choose(obs, row["prior"]) == row["prior"]


def test_report_distinguishes_winning_the_next_boss_from_clearing_act_three():
    row = offer("Backflip", "Malaise")
    outcome = [[33, 2, "DEATH", 0], [50, 3, "DEATH", 0], [55, 4, "VICTORY", 1]]
    row.update(act=2, prior=121, chosen=122, worlds=[{"results": outcome}], parent=0)
    rates = summarize([row])["rates"]
    assert rates["prior"]["next_boss"] == 0
    assert rates["chosen"]["next_boss"] == 1
    assert rates["chosen"]["act3_clear"] == 0
    assert rates["skip"]["heart_killed"] == 1
    with pytest.raises(ValueError, match="one changed offer"):
        summarize([row, row])
