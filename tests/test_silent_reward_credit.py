from copy import deepcopy

import pytest

from scripts.silent_reward_credit import (
    attribute,
    branches,
    paired_prefix,
    retry_difference,
    summarize,
)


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
    with pytest.raises(ValueError, match="Unpaired"):
        paired_prefix(original, dict(changed, game_seed="64"), changes)
    changes[1]["suffix"][0] = 1
    with pytest.raises(ValueError, match="Invalid alternative"):
        list(branches([changed], records))
