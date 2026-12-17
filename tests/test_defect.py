"""Exercise Defect decisions that have no immediate damage payoff."""

import numpy as np
from sts_env import vocab_names

from stsbot.a20.defect import ORDER, DefectSearch, route
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB, Tactics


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


def test_ascent_values_extra_orb_capacity_and_health():
    game = Runs(3, 42, character="defect")
    planner = DefectSearch(game)
    out = game.observe()
    for name in ("scalars", "powers", "monsters", "orbs"):
        out[name][:] = 0
    out["orbs"][1, 0, 0] = vocab_names()["orb"].index("Empty") + 1
    out["scalars"][2, planner.s["hp"]] = 5
    usual = planner._potential(out)
    planner.ascent = True
    ascent = planner._potential(out)
    assert usual[0] == usual[1]
    assert ascent[1] > ascent[0]
    assert ascent[2] - ascent[0] > usual[2] - usual[0]


def test_adaptive_trades_frost_for_lightning_in_long_fights():
    game = Runs(6, 42, character="defect")
    planner = DefectSearch(game)
    planner.ascent = True
    obs = game.observe()
    for name in ("scalars", "powers", "monsters", "orbs"):
        obs[name][:] = 0
    obs["scalars"][:, planner.s["act"]] = 2
    obs["scalars"][:, planner.s["turn"]] = [11, 11, 14, 14, 17, 17]
    obs["orbs"][::2, 0] = [planner.frost, 5, 8]
    obs["orbs"][1::2, 0] = [planner.lightning, 6, 11]
    early = planner._potential(obs)
    assert (early[::2] > early[1::2]).all()
    planner.adaptive = True
    updated = planner._potential(obs)
    np.testing.assert_array_equal(early[:2], updated[:2])
    assert updated[0] > updated[2] > updated[4]
    assert updated[1] < updated[3] < updated[5]
    assert updated[5] > updated[4]


def test_ascent_draft_considers_focus_protection_and_frost_counts():
    game = Runs(1, 42, character="defect")
    rules = Tactics(game.schema, "defect", expedition=True, route=route)
    rules.ascent = True
    obs = game.observe()
    state = obs["scalars"][0]
    cards = obs["cards"][0]
    cards[:] = 0
    deck = game.schema.code("loc", "DECK")
    cards[0, :4] = [CARDS.index("Defragment"), deck, -1, 1]
    cards[1, :4] = [CARDS.index("Glacier"), deck, -1, 1]
    obs["relics"][0, 0, 0] = RELICS.index("Pandora's Box")
    bias, slots = np.flatnonzero((VERB == "SELECT_CARD") & (SOURCE >= 10))[:2]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    obs["mask"][0] = 0
    obs["mask"][0, [bias, slots, skip]] = 1
    cards[SOURCE[bias], 0] = CARDS.index("Biased Cognition")
    cards[SOURCE[slots], 0] = CARDS.index("Capacitor")

    def pick():
        return route(rules, obs, 0, "CARD_REWARD", state, bias)

    assert pick() == skip
    cards[1, 3] = 2
    assert pick() == slots
    cards[2, :4] = [CARDS.index("Core Surge"), deck, -1, 1]
    assert pick() == bias
    cards[2, 1] = game.schema.code("loc", "OFFER_REWARD")
    assert pick() == slots
    obs["relics"][0, 1, 0] = RELICS.index("OrangePellets")
    assert pick() == bias
