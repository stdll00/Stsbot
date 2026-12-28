import numpy as np
import pytest

from stsbot.a20.environment import Runs
from stsbot.a20.route import EVENTS
from stsbot.a20.silent_route import SilentRoute
from stsbot.a20.tactics import MARK_OF_THE_BLOOM, SOURCE, VERB


@pytest.fixture
def decision():
    game = Runs(1, 0, character="silent", ascension=0)
    obs = {name: value[0].copy() for name, value in game.observe().items()}
    rule = SilentRoute(game.schema)
    slots = {int(SOURCE[a]): int(a) for a in np.flatnonzero(VERB == "CHOOSE_OPTION")}
    obs["mask"][:] = 0
    obs["mask"][[slots[0], slots[1]]] = 1
    obs["scalars"][rule.s["decision_kind"]] = rule.event
    return rule, obs, slots


def test_keep_original_slot_positions_at_altar(decision):
    rule, obs, slots = decision
    state = obs["scalars"]
    state[rule.s["event_id"]] = EVENTS.index("Forgotten Altar")
    obs["mask"][slots[0]] = 0
    obs["mask"][slots[2]] = 1
    state[rule.s["hp"]] = 31
    assert rule.choose(obs, slots[2]) == slots[1]
    state[rule.s["hp"]] = 30
    assert rule.choose(obs, slots[1]) == slots[2]
    obs["mask"][slots[0]] = 1
    assert rule.choose(obs, slots[1]) == slots[0]


def test_early_elites_preserve_the_path_to_the_burning_elite(decision):
    base, obs, slots = decision
    schema = Runs(1, 0, character="silent", ascension=0).schema
    rule = SilentRoute(schema, early_elites=True)
    state, s = obs["scalars"], rule.s
    state[s["decision_kind"]] = rule.map
    state[s["act"]] = 1
    state[s["hp"]], state[s["max_hp"]] = 56, 80
    paths, p = obs["paths"], rule.p
    paths[1, p["symbol"]] = rule.room.index("EVENT")
    paths[2, p["symbol"]] = rule.room.index("ELITE")
    paths[1, p["green_key"]], paths[2, p["green_key"]] = 1, 2
    assert rule.choose(obs, slots[0]) == slots[0]
    paths[2, p["green_key"]] = 1
    assert rule.choose(obs, slots[0]) == slots[1]
    assert base.choose(obs, slots[0]) == slots[0]
    state[s["act"]] = 2
    assert rule.choose(obs, slots[0]) == slots[1]
    state[s["hp"]] = 55
    assert rule.choose(obs, slots[0]) == slots[0]
    state[s["hp"]] = 80
    state[s["act"]] = 3
    assert rule.choose(obs, slots[0]) == slots[0]
    state[s["act"]] = 2
    obs["mask"][slots[1]] = 0
    assert rule.choose(obs, slots[0]) == slots[0]


@pytest.mark.parametrize("field,value", [("ascension", 1), ("final_act", 0), ("obs_overflow", 1)])
def test_free_removal_only_on_complete_a0_heart_observations(decision, field, value):
    rule, obs, slots = decision
    obs["scalars"][rule.s["event_id"]] = EVENTS.index("Purifier")
    assert rule.choose(obs, slots[1]) == slots[0]
    obs["scalars"][rule.s[field]] = value
    assert rule.choose(obs, slots[1]) == slots[1]


def test_smith_when_rest_cannot_heal_before_shield_and_spear(decision):
    rule, obs, slots = decision
    state = obs["scalars"]
    state[rule.s["decision_kind"]] = rule.fire
    state[rule.s["act"]] = 4
    obs["options"][0, 1] = rule.camp.index("RestOption")
    obs["options"][1, 1] = rule.camp.index("SmithOption")
    state[rule.s["hp"]] = state[rule.s["max_hp"]]
    assert rule.choose(obs, slots[0]) == slots[1]
    state[rule.s["hp"]] -= 20
    assert rule.choose(obs, slots[0]) == slots[0]
    obs["relics"][0, 0] = MARK_OF_THE_BLOOM
    assert rule.choose(obs, slots[0]) == slots[1]
    obs["mask"][slots[1]] = 0
    assert rule.choose(obs, slots[0]) == slots[0]
