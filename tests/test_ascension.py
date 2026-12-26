import numpy as np
import pytest
from sts_env import eval_seed

from scripts.ascension_report import summary
from scripts.ascension_search import fork_floor, reward_choice
from stsbot.a20.environment import CONFIG, Runs, config_for
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def test_ascension_checks_start_and_preserves_default():
    for level in (0, 1, 19, 20):
        game = Runs(1, 7, [eval_seed(7, 0)], "watcher", ascension=level)
        raw = game.observe()["scalars"][0]
        assert raw[game.schema.col("scalars", "ascension")] == level
    for level in (-1, 21, 1.5, True):
        with pytest.raises(ValueError, match="ascension"):
            config_for("watcher", ascension=level)
    assert CONFIG["sts"]["neow_ascension"] == 20
    assert config_for("silent")["sts"]["neow_ascension"] == 20


def test_trigger_follows_the_encounter_and_preserves_boss_floor():
    assert [fork_floor("heart", level) for level in (0, 19, 20)] == [55, 55, 56]
    assert [fork_floor("beam", level) for level in (0, 19, 20)] == [54, 54, 55]
    assert [fork_floor("double", level) for level in (0, 19, 20)] == [50] * 3


def test_clear_without_keys_is_not_a_heart_win():
    result = {
        "character": "watcher",
        "ascension": 10,
        "seed": 7,
        "index": 0,
        "game_seed": eval_seed(7, 0),
        "illegal_actions": 0,
        "start_floor": 0,
        "act": 3,
        "outcome": "VICTORY",
        "floor": 51,
        "heart_killed": 0,
    }
    before = dict(result, floor=50, outcome="DEATH")
    counts = summary("trial", "test", [result], [before])
    assert counts["clear"] == counts["clear_gain"] == 1
    assert counts["wins"] == counts["heart"] == counts["act4"] == 0
    with pytest.raises(ValueError, match="Unpaired"):
        summary("trial", "test", [result], [dict(before, ascension=20)])


def test_cycle_and_trim_only_change_eligible_rewards():
    first, second = np.flatnonzero(VERB == "SELECT_CARD")[:2]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    mask = np.zeros_like(VERB, dtype=bool)
    mask[[first, second, skip]] = True
    cards = np.zeros((max(SOURCE[first], SOURCE[second]) + 2, 5), dtype=int)
    cards[-1, 1], cards[-1, 3], cards[-1, 0] = 9, 16, CARDS.index("Strike_P")
    state = np.zeros(80, dtype=int)
    state[2], state[33] = 2, 16
    obs = {"cards": cards, "mask": mask, "scalars": state}
    cards[SOURCE[first], 0] = CARDS.index("Wallop")
    cards[SOURCE[second], 0] = CARDS.index("MentalFortress")
    assert reward_choice(obs, first, 9, True) == first
    assert reward_choice(obs, skip, 9, False) == second
    cards[SOURCE[first], 0] = CARDS.index("FollowUp")
    cards[SOURCE[second], 0] = CARDS.index("Halt")
    assert reward_choice(obs, first, 9, False) == first
    assert reward_choice(obs, first, 9, True) == skip
    state[31] = 1
    assert reward_choice(obs, first, 9, True) == first
