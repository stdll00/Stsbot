"""Exercise Defect decisions that have no immediate damage payoff."""

import numpy as np

from stsbot.a20.defect import ORDER, DefectSearch, route
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, SOURCE, VERB, Tactics


def test_defect_powers_and_orbs_affect_the_continuation_value():
    game = Runs(6, 42, character="defect")
    planner = DefectSearch(game)
    out = game.observe()
    out["scalars"][:] = 0
    out["monsters"][:] = 0
    out["orbs"][:] = 0
    out["powers"][:] = 0
    # The engine stores active Electrodynamics with -1 stacks.
    out["powers"][1, 0, 1:3] = [planner.powers["Electro"], -1]
    out["powers"][2, 0, 1:3] = [planner.powers["Repair"], 7]
    out["powers"][3, 0, 1:3] = [planner.powers["Echo Form"], 1]
    out["orbs"][4, 0] = [planner.frost, 2, 5]
    out["orbs"][5, 0] = [planner.dark, 6, 18]
    score = planner._potential(out)
    assert (score[1:] > score[0]).all()


def test_defect_rest_before_act_two_boss_and_preserve_final_key_choice():
    assert set(ORDER) <= set(CARDS)
    game = Runs(1, 42, character="defect")
    rules = Tactics(game.schema, "defect", expedition=True, route=route)
    obs = game.observe()
    state = obs["scalars"][0]
    s = rules.s
    state[[s["act"], s["floor"], s["hp"], s["max_hp"]]] = [2, 32, 54, 70]
    rest, smith, recall = np.flatnonzero(VERB == "CHOOSE_OPTION")[:3]
    obs["mask"][:] = 0
    obs["mask"][0, [rest, smith, recall]] = 1
    for option, name in ((rest, "RestOption"), (smith, "SmithOption"), (recall, "RecallOption")):
        obs["options"][0, SOURCE[option], 1] = rules.camp.index(name)
    assert route(rules, obs, 0, "CAMPFIRE", state, smith) == rest
    state[[s["act"], s["floor"]]] = [3, 49]
    assert route(rules, obs, 0, "CAMPFIRE", state, recall) == recall


def test_defect_defer_bias_during_a_long_fight():
    game = Runs(3, 42, character="defect")
    planner = DefectSearch(game)
    out = game.observe()
    out["scalars"][:] = 0
    out["orbs"][:] = 0
    out["monsters"][:] = 0
    out["monsters"][:, 0, planner.monster_hp] = [250, 12, 250]
    out["powers"][:] = 0
    out["powers"][:, 0, 1:3] = [planner.powers["Focus"], 4]
    out["powers"][:2, 1, 1:3] = [planner.powers["Bias"], 1]
    long, short, protected = planner._potential(out)
    assert long < short < protected
