"""Check how adaptive play prepares for Act 2 and handles its boss fights."""

from pathlib import Path

import numpy as np
import pytest

from stsbot.a20 import heart
from stsbot.a20.benchmark import city_summary
from stsbot.a20.environment import Runs
from stsbot.a20.route import EVENTS, adjust
from stsbot.a20.tactics import CARDS, SOURCE, VERB, Tactics
from stsbot.a20.turn import POTIONS, TurnSearch

EXAMPLES = Path("experiments/characters/city")


def test_city_summary_uses_only_act_two_entrants_as_denominator():
    runs = [{"act": 1, "floor": 16}]
    assert "到達は 0 回" in city_summary(runs)
    runs.extend({"act": a, "floor": f} for a, f in [(2, 29), (2, 33), (3, 41), (4, 57)])
    report = city_summary(runs)
    assert "道中で 1 敗" in report and "ボス戦で 1 敗" in report
    assert "2 回（50.0%）" in report


@pytest.mark.parametrize("character", ["watcher", "defect"])
def test_boss_summons_have_an_extra_cost_until_killed(character):
    game = Runs(5, 18, character=character)
    search = TurnSearch(game)
    obs = game.observe()
    state = obs["scalars"]
    state[:, search.s["act"]] = [2, 2, 2, 2, 3]
    state[:, search.s["room_kind"]] = search.boss
    state[3, search.s["room_kind"]] = search.elite
    monsters = obs["monsters"]
    monsters[:] = 0
    monsters[:, 0, search.hp_col] = 300
    monsters[[0, 1, 3, 4], 1, search.minion_col] = 1
    monsters[[0, 1, 3, 4], 1, search.hp_col] = [40, 12, 40, 40]
    monsters[0, 2, search.minion_col] = 1
    monsters[0, 2, search.hp_col] = 30
    np.testing.assert_array_equal(search._boss_pressure(obs), [90, 22, 0, 0, 0])


def test_silent_can_clear_artifact_without_spending_poison():
    game = Runs(3, 2, character="silent")
    search = TurnSearch(game)
    obs = game.observe()
    state = obs["scalars"]
    state[:, search.s["act"]] = 2
    state[:, search.s["room_kind"]] = search.boss
    powers = obs["powers"]
    powers[:] = 0
    powers[:, 0, :3] = [0, search.powers["Artifact"], 2]
    powers[0, 1, :3] = [2, search.powers["Artifact"], 3]
    powers[1, 1, :3] = [2, search.powers["Artifact"], 1]
    np.testing.assert_array_equal(search._boss_pressure(obs), [30, 10, 0])


def test_opening_potion_respects_legal_mask_danger_and_excluded_slots():
    game = Runs(8, 2, character="watcher")
    search = TurnSearch(game)
    obs = game.observe()
    state = obs["scalars"]
    state[:, search.s["act"]] = 2
    state[4, search.s["act"]] = 3
    state[:, search.s["room_kind"]] = search.normal
    state[2:6, search.s["room_kind"]] = search.boss
    state[6:, search.s["room_kind"]] = search.elite
    state[:, search.s["turn"]] = 1
    state[3, search.s["turn"]] = 2
    state[:, search.s["hp"]] = 58
    state[1, search.s["hp"]] = 30
    state[:, search.s["decision_kind"]] = search.combat
    use = np.flatnonzero(VERB == "USE_POTION")[0]
    obs["mask"][:] = 0
    obs["mask"][:, use] = 1
    obs["mask"][6, use] = 0
    obs["potions"][:, SOURCE[use], search.potion_col] = POTIONS.index("Ancient Potion")
    obs["potions"][7, SOURCE[use], search.potion_col] = POTIONS.index("Block Potion")
    actions = np.zeros(len(state), dtype=int)
    slots = np.ones(len(state), dtype=bool)
    slots[5] = False  # inactive or already a free kill
    search.opening_potions(obs, slots, actions)
    assert actions.tolist() == [0, use, use, 0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "character,card", [("silent", "Wraith Form v2"), ("watcher", "SpiritShield")]
)
def test_fill_a_skipped_first_boss_offer_only(character, card):
    game = Runs(1, 11, character=character)
    rules = Tactics(game.schema, character)
    obs = game.observe()
    state = obs["scalars"][0]
    select, other = np.flatnonzero((VERB == "SELECT_CARD") & (SOURCE >= 10))[:2]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    obs["mask"][:] = 0
    obs["mask"][0, [select, other, skip]] = 1
    obs["cards"][0, SOURCE[select], 0] = CARDS.index(card)
    state[rules.s["floor"]] = 16
    assert adjust(rules, obs, 0, "CARD_REWARD", state, skip) == select
    assert adjust(rules, obs, 0, "CARD_REWARD", state, other) == other
    state[rules.s["floor"]] = 20
    assert adjust(rules, obs, 0, "CARD_REWARD", state, skip) == skip
    state[rules.s["floor"]] = 16
    obs["mask"][0, select] = 0
    assert adjust(rules, obs, 0, "CARD_REWARD", state, skip) == skip


@pytest.mark.parametrize("event,pick", [("Colosseum", 0), ("Drug Dealer", 2), ("Cursed Tome", 1)])
def test_city_event_options_are_not_renumbered_after_masking(event, pick):
    game = Runs(1, 11, character="defect")
    rules = Tactics(game.schema, game.character)
    obs = game.observe()
    state = obs["scalars"][0]
    slots = np.flatnonzero(VERB == "CHOOSE_OPTION")[:3]
    obs["mask"][:] = 0
    obs["mask"][0, slots] = 1
    state[rules.s["event_id"]] = EVENTS.index(event)
    fallback = slots[(pick + 1) % len(slots)]
    assert adjust(rules, obs, 0, "EVENT", state, fallback) == slots[pick]
    obs["mask"][0, slots[pick]] = 0
    assert adjust(rules, obs, 0, "EVENT", state, fallback) == fallback


@pytest.mark.parametrize("character,index", [("defect", 175), ("watcher", 152), ("silent", 31)])
def test_city_examples_diverge_at_the_boss_and_reach_act_three(character, index):
    model = Path(f"models/a20/{character}/paired.npz")
    before, after = [
        heart.read_records(
            [EXAMPLES / f"{character}-{name}.jsonl"], model, 2035, index, 1, character
        )[0]
        for name in ("before", "after")
    ]
    assert heart.replay(before)["floor"] == 33
    assert heart.replay(after)["act"] == 3
    game = Runs(1, 2035, [before["game_seed"]], character)
    for a, b in zip(before["actions"], after["actions"]):
        if a != b:
            break
        game.step([a])
    else:
        pytest.fail("Expected a change in boss fight decisions")
    assert game.observe()["scalars"][0, game.schema.col("scalars", "floor")] == 33


def test_defect_preserves_hp_after_bloom_and_gets_back_to_act_four():
    model = Path("models/a20/defect/paired.npz")
    original, before, after = [
        heart.read_records([EXAMPLES / f"bloom-{name}.jsonl"], model, 2041, 75, 1, "defect")[0]
        for name in ("original", "before", "after")
    ]
    assert heart.replay(original)["floor"] == 55
    assert heart.replay(before)["floor"] == 51
    result = heart.replay(after)
    assert result["keys"] == 3 and result["floor"] == 55
    assert result["last_encounter"] == "Shield and Spear"
    heart._init(None, model, "defect")
    actual = heart._play((2041, 75, "defect", "adaptive"))
    assert actual["actions"] == after["actions"]
