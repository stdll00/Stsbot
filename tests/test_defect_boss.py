import numpy as np
import pytest

from scripts.defect_credit import fit_boss
from stsbot.a20.defect_act1 import offers, reward
from stsbot.a20.defect_boss import BOSSES, BossDraft, FirstBossSearch
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, SOURCE


def test_same_offer_depends_on_boss_and_existing_orbs():
    game = Runs(1, 0, [7035786201813485553], "defect")
    for action in [207, 208, 107, 239, 208, 8, 2, 0, 15, 15, 15, 0, 2, 2, 208]:
        game.step([action])
    obs = game.observe()
    draft = BossDraft(game.schema)
    obs["cards"][0, SOURCE[121], 0] = CARDS.index("Ball Lightning")
    assert offers(obs, 0)[123] == "Cold Snap"
    state = obs["scalars"][0]
    state[draft.boss] = BOSSES.index("Hexaghost")
    assert reward(obs, 0, 240, draft.scores(obs, 0)) == 121
    state[draft.boss] = BOSSES.index("The Guardian")
    assert reward(obs, 0, 240, draft.scores(obs, 0)) == 123
    cards = obs["cards"][0]
    # Two copies already owned remove the frost shortage.
    i = np.flatnonzero(cards[:, 0] == CARDS.index("Strike_B"))[0]
    cards[i, 0] = CARDS.index("Cold Snap")
    assert draft.scores(obs, 0)["Cold Snap"] < 0.16


def test_city_gain_uses_all_siblings_including_act_one_deaths():
    groups = [
        {
            "boss": boss,
            "game_seed": i,
            "ascension": 20,
            "branches": [
                {"card": "Glacier", "action": 121, "clear": won},
                {"card": "SKIP", "action": 240, "clear": skip},
            ],
        }
        for i, (boss, won, skip) in enumerate(
            [
                ("Hexaghost", False, True),
                ("The Guardian", True, False),
                ("The Guardian", True, True),
            ]
        )
    ]
    city = {(0, 240): True, (1, 121): True, (2, 121): True, (2, 240): False}
    fit = fit_boss(groups, city)
    assert fit["act1"]["Hexaghost"]["Glacier"] < 0
    assert fit["act1"]["The Guardian"]["Glacier"] > 0
    assert fit["act2"]["Glacier"] == pytest.approx(1 / 83, abs=1e-6)
    with pytest.raises(ValueError, match="Unexpected"):
        fit_boss(groups, {**city, (0, 121): True})


def test_boss_search_gate_and_value_on_live_combat():
    games = Runs(3, 0, character="defect")
    plan = FirstBossSearch(games)
    state = games.observe()["scalars"].copy()
    s = plan.s
    state[:, s["act_boss_id"]] = [plan.hexa, plan.guardian, plan.slime]
    state[:, s["hp"]] = 30
    state[:, s["block"]] = 10
    state[:, s["incoming_max"]] = [36, 0, 45]
    assert plan.danger(state).tolist() == [True, True, False]
    state[:, s["ascension"]] = 0
    state[:, s["block"]] += 1
    assert not plan.danger(state).any()
    # Exercise the network on a real hand without changing the live world.
    game = Runs(1, 0, [15033927686116026482], "defect")
    for action in [207, 208, 107, 78, 239, 209]:
        game.step([action])
    planner = FirstBossSearch(game)
    obs = game.observe()
    before = obs["cards"].copy()
    action = planner.plan(np.array([True]))[0]
    assert action >= 0 and obs["mask"][0, action]
    np.testing.assert_array_equal(before, game.observe()["cards"])
    assert game.env.pool_live == 0
