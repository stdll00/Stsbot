from copy import deepcopy

import numpy as np
import pytest

from scripts.silent_reward_credit import (
    attribute,
    branches,
    duplicate_play,
    outcome,
    paired_prefix,
    retry_difference,
    summarize,
)
from stsbot.a20.environment import Runs
from stsbot.a20.silent_lethal import TARGET
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def test_same_card_choice_can_restore_or_lose_a_run():
    changes = [
        {"from": "skip", "to": "Backflip", "act": 1},
        {
            "from": "Dash",
            "to": "Leg Sweep",
            "act": 2,
            "result": {"act": 4, "floor": 55, "heart_killed": 1, "outcome": "VICTORY"},
        },
        {
            "from": "Strike_G",
            "to": "skip",
            "act": 3,
            "result": {"act": 3, "floor": 50, "heart_killed": 0, "outcome": "DEATH"},
        },
    ]
    attribute([0, 0, 0], [1, 1, 0], changes)
    assert [x["gain"] for x in changes] == [[1, 1, 1], [-1, -1, -1], [1, 1, 0]]
    metrics = summarize([{"changes": changes}, {"changes": []}])
    assert metrics["changed_games"] == 1
    assert metrics["reversals"] == {"clear": 1, "heart": 1, "kill": 1}
    assert metrics["total"]["clear"] == {"gain": 2, "loss": 1}
    assert metrics["by_type"]["switch"]["kill"]["loss"] == 1
    assert metrics["by_pair"]["skip -> Backflip"]["clear"]["gain"] == 1
    assert metrics["by_act"]["3"]["heart"]["gain"] == 1
    with pytest.raises(ValueError, match="Unexplained"):
        attribute([0, 0, 0], [1, 0, 0], [])


def test_potion_retry_has_separate_credit_when_preceding_a_reward():
    original = {
        "index": 1,
        "game_seed": "2",
        "actions": [7, 8, 9],
        "interventions": {"combat": [[1, 78, 8]]},
    }
    changed = {
        "index": 1,
        "game_seed": "2",
        "actions": [7, 1, 2],
        "interventions": {"combat": [[1, 78, 1]]},
    }
    assert retry_difference(original, changed) == 1
    assert retry_difference(original, original) is None
    changes = [
        {"step": 1, "retry": True, "old": 8, "new": 1},
        {
            "step": 2,
            "old": 4,
            "new": 2,
            "from": "skip",
            "to": "Deflect",
            "act": 3,
            "suffix": [4, 3],
            "result": {"act": 4, "floor": 54, "outcome": "DEATH", "heart_killed": 0},
        },
    ]
    paired_prefix(original, changed, changes)
    attribute([0, 0, 0], [0, 0, 0], changes)
    records = [{"changes": changes, "index": 1, "game_seed": "2"}]
    metrics = summarize(records)
    assert metrics["potion_retries"]["clear"] == {"gain": 1, "loss": 0}
    assert metrics["total"]["clear"] == {"gain": 0, "loss": 1}
    assert metrics["reversals"]["clear"] == 0
    assert next(branches([changed], records))["actions"] == [7, 1, 4, 3]
    unrelated = deepcopy(original)
    unrelated["interventions"]["combat"][0][1] = 71
    with pytest.raises(ValueError, match="Inconsistent"):
        retry_difference(unrelated, changed)
    with pytest.raises(ValueError, match="First difference"):
        paired_prefix(original, changed, changes[1:])
    with pytest.raises(ValueError, match="First difference"):
        paired_prefix(original, changed, [dict(changes[0], new=90)])
    with pytest.raises(ValueError, match="original order"):
        paired_prefix(original, changed, [changes[0], changes[0]])
    with pytest.raises(ValueError, match="Unpaired"):
        paired_prefix(original, dict(changed, game_seed="64"), changes)
    changes[1]["suffix"][0] = 1
    with pytest.raises(ValueError, match="Invalid alternative"):
        list(branches([changed], records))


def test_target_credit_can_win_the_city_and_lose_the_run():
    metrics = ("act3", "boss", "clear", "heart", "kill")
    first = {"act": 2, "card": "Shiv", "from": "TheCollector", "to": "TorchHead"}
    after_first = {"act": 3, "floor": 50, "outcome": "DEATH", "heart_killed": 0}
    changes = [first, dict(first, card="Strike_G", result=after_first)]
    start = outcome(dict(after_first, floor=33, act=2), metrics)
    end = outcome(dict(after_first, floor=39), metrics)
    attribute(start, end, changes, metrics)
    assert changes[0]["gain"] == [1, 1, 0, 0, 0]
    assert changes[1]["gain"] == [0, -1, 0, 0, 0]
    summary = summarize([{"changes": changes}], "target", metrics)
    assert summary["by_type"]["Shiv"]["act3"]["gain"] == 1
    assert summary["by_type"]["Strike_G"]["boss"]["loss"] == 1
    assert summary["total"]["clear"] == {"gain": 0, "loss": 0}
    assert summary["reversals"]["boss"] == 1


def test_separate_paths_to_an_identical_room_count_as_a_change():
    changes = [{"from": "TREASURE", "to": "TREASURE", "act": 1}]
    attribute([0, 0, 0], [1, 0, 0], changes)
    summary = summarize([{"changes": changes}], "map")
    assert summary["by_type"]["same_room"]["clear"]["gain"] == 1


def test_progress_reports_reward_types_across_all_five_milestones():
    metrics = ("act3", "boss", "clear", "heart", "kill")
    change = {"from": "skip", "to": "Caltrops", "act": 1}
    attribute([0] * 5, [1, 1, 1, 1, 0], [change], metrics)
    summary = summarize([{"changes": [change]}], "progress", metrics)
    assert summary["by_type"]["take"]["boss"] == {"gain": 1, "loss": 0}
    assert summary["by_type"]["take"]["kill"] == {"gain": 0, "loss": 0}


def test_duplicate_strikes_are_separate_from_route_credit():
    schema = Runs(1, 0, character="silent", ascension=0).schema
    batch = schema.alloc_rows(1, tables=("cards", "hand_dmg"))
    old, new = np.flatnonzero((VERB == "PLAY") & (TARGET == 0))[:2]
    cards, damage = batch["cards"][0], batch["hand_dmg"][0]
    cards.fill(0)
    damage.fill(0)
    for move in (old, new):
        cards[SOURCE[move], 0] = CARDS.index("Strike_G")
        cards[SOURCE[move], schema.col("cards", "pos")] = SOURCE[move]
        damage[SOURCE[move], 0] = 6
    name = duplicate_play(schema, batch, old, new)
    assert name == "Strike_G"
    damage[SOURCE[old], 0] = 8
    with pytest.raises(ValueError, match="damage"):
        duplicate_play(schema, batch, old, new)
    with pytest.raises(ValueError, match="Unexplained"):
        duplicate_play(schema, batch, old, old)
    changes = [
        {"duplicate": name},
        {
            "act": 2,
            "from": "SHOP",
            "to": "EVENT",
            "result": {"act": 4, "floor": 54, "outcome": "DEATH", "heart_killed": 0},
        },
    ]
    attribute([0, 0, 0], [0, 0, 0], changes)
    summary = summarize([{"changes": changes}], "map")
    assert summary["duplicate_plays"]["clear"]["gain"] == 1
    assert summary["total"]["clear"] == {"gain": 0, "loss": 1}
    assert summary["reversals"]["clear"] == 0


def test_duplicate_hand_selection_cannot_hide_a_different_card_or_a_reward():
    schema = Runs(1, 0, character="silent", ascension=0).schema
    batch = schema.alloc_rows(1, tables=("scalars", "cards", "hand_dmg"))
    old, new = np.flatnonzero((VERB == "SELECT_CARD") & (SOURCE < 3))[:2]
    kind = schema.col("scalars", "decision_kind")
    batch["scalars"][0, kind] = schema.code("decision_kind", "HAND_SELECT")
    batch["hand_dmg"].fill(0)
    cards = batch["cards"][0]
    cards.fill(0)
    for move in (old, new):
        cards[SOURCE[move], 0] = CARDS.index("Defend_G")
        cards[SOURCE[move], schema.col("cards", "loc")] = schema.code("loc", "HAND")
        cards[SOURCE[move], schema.col("cards", "pos")] = SOURCE[move]
    name = duplicate_play(schema, batch, old, new, selection=True)
    assert name == "Defend_G"
    cards[SOURCE[new], schema.col("cards", "upgrades")] = 1
    with pytest.raises(ValueError, match="attributes"):
        duplicate_play(schema, batch, old, new, selection=True)
    cards[SOURCE[new], schema.col("cards", "upgrades")] = 0
    batch["scalars"][0, kind] = schema.code("decision_kind", "CARD_REWARD")
    with pytest.raises(ValueError, match="current hand"):
        duplicate_play(schema, batch, old, new, selection=True)
    entries = [{"duplicate": name, "selection": True, "gain": [1, 0, 0]}]
    info = summarize([{"changes": entries}], "progress")
    assert info["duplicate_selections"]["decisions"] == 1
    assert info["total"]["clear"]["gain"] == 0
