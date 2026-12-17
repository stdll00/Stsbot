"""Public routing can supersede bad options, never the engine's legal mask."""

import numpy as np
import pytest

from stsbot.a20.environment import Runs
from stsbot.a20.route import COST, EVENTS, NEOW, adjust
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB, Tactics


@pytest.fixture
def board():
    game = Runs(1, 9, character="silent")
    rules = Tactics(game.schema, game.character)
    obs = game.observe()
    state = obs["scalars"][0]
    choices = np.flatnonzero(VERB == "CHOOSE_OPTION")[:3]
    obs["mask"][:] = 0
    obs["mask"][0, choices] = 1
    return rules, obs, state, choices


def test_big_fish_heals_an_injured_player_instead_of_taking_a_curse(board):
    rules, obs, state, (heal, max_hp, box) = board
    state[rules.s["event_id"]] = EVENTS.index("Big Fish")
    state[rules.s["hp"]] = 6
    assert adjust(rules, obs, 0, "EVENT", state, box) == heal
    state[rules.s["hp"]] = state[rules.s["max_hp"]]
    assert adjust(rules, obs, 0, "EVENT", state, box) == max_hp
    state[rules.s["event_id"]] = EVENTS.index("The Cleric")
    obs["mask"][0, max_hp] = 0
    assert adjust(rules, obs, 0, "EVENT", state, box) == box


def test_neow_accounts_for_the_cost_of_a_rare_offer(board):
    rules, obs, state, (heal, relic, rare) = board
    offers = obs["options"][0]
    offers[SOURCE[heal], 1:3] = [NEOW.index("TEN_PERCENT_HP_BONUS"), COST.index("NONE")]
    offers[SOURCE[relic], 1:3] = [NEOW.index("RANDOM_COMMON_RELIC"), COST.index("NONE")]
    offers[SOURCE[rare], 1:3] = [NEOW.index("THREE_RARE_CARDS"), COST.index("CURSE")]
    assert adjust(rules, obs, 0, "NEOW", state, rare) == relic
    offers[SOURCE[rare], 2] = COST.index("NO_GOLD")
    assert adjust(rules, obs, 0, "NEOW", state, heal) == rare


def test_rest_does_not_replace_the_last_key(board):
    rules, obs, state, (recall, rest, smith) = board
    camp = obs["options"][0]
    for a, name in [(recall, "RecallOption"), (rest, "RestOption"), (smith, "SmithOption")]:
        camp[SOURCE[a], 1] = rules.camp.index(name)
    state[rules.s["hp"]] = 1
    assert adjust(rules, obs, 0, "CAMPFIRE", state, smith) == rest
    state[rules.s["act"]] = 3
    state[rules.s["floor"]] = 49
    assert adjust(rules, obs, 0, "CAMPFIRE", state, recall) == recall


def test_keep_the_burning_elite_reachable_in_act_three(board):
    rules, obs, state, (fire, elite, shop) = board
    for a, room in [(fire, "REST"), (elite, "ELITE"), (shop, "SHOP")]:
        path = obs["paths"][0, SOURCE[a] + 1]
        path[rules.schema.col("paths", "symbol")] = rules.schema.code("room_symbol", room)
        path[rules.schema.col("paths", "green_key")] = 1 if a == elite else 2
    state[rules.s["act"]] = 3
    assert adjust(rules, obs, 0, "MAP", state, fire) == elite
    state[rules.s["emerald_key"]] = 1
    assert adjust(rules, obs, 0, "MAP", state, elite) == fire


def test_shop_does_not_buy_unavailable_membership(board):
    rules, obs, state, (leave, buy, discount) = board
    for a, name in [(buy, "Pantograph"), (discount, "Membership Card")]:
        obs["options"][0, SOURCE[a], :2] = [
            rules.schema.code("option_kind", "SHOP_RELIC"),
            RELICS.index(name),
        ]
    assert adjust(rules, obs, 0, "SHOP", state, leave) == discount
    obs["mask"][0, discount] = 0
    assert adjust(rules, obs, 0, "SHOP", state, leave) == buy


def test_multi_cast_needs_dark_in_the_deck_and_a_legal_final_offer():
    game = Runs(1, 2035, character="defect")
    rules = Tactics(game.schema, game.character)
    obs = game.observe()
    state = obs["scalars"][0]
    cards = obs["cards"][0]
    cards[:] = 0
    pick = np.flatnonzero((VERB == "SELECT_CARD") & (SOURCE >= 10))[0]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    obs["mask"][:] = 0
    obs["mask"][0, [pick, skip]] = 1
    cards[SOURCE[pick], :2] = [CARDS.index("Multi-Cast"), game.schema.code("loc", "OFFER_REWARD")]
    cards[0, :2] = [CARDS.index("Darkness"), game.schema.code("loc", "OFFER_REWARD")]

    def decide():
        return adjust(rules, obs, 0, "CARD_REWARD", state, skip)

    state[rules.s["act"]] = 4
    assert decide() == skip
    cards[0, 1] = game.schema.code("loc", "DECK")
    assert decide() == pick
    state[rules.s["act"]] = 3
    assert decide() == skip
    state[rules.s["act"]] = 4
    obs["mask"][0, pick] = 0
    assert decide() == skip


def test_no_healing_prioritizes_legal_key_or_upgrade_before_rest(board):
    rules, obs, state, (recall, rest, smith) = board
    for a, name in [(recall, "RecallOption"), (rest, "RestOption"), (smith, "SmithOption")]:
        obs["options"][0, SOURCE[a], 1] = rules.camp.index(name)
    state[rules.s["act"]] = 3
    state[rules.s["floor"]] = 46
    state[rules.s["hp"]] = 1
    assert adjust(rules, obs, 0, "CAMPFIRE", state, rest) == rest
    obs["relics"][0, 1, 0] = RELICS.index("Mark of the Bloom")
    assert adjust(rules, obs, 0, "CAMPFIRE", state, rest) == recall
    obs["mask"][0, recall] = 0
    assert adjust(rules, obs, 0, "CAMPFIRE", state, rest) == smith
    obs["mask"][0, smith] = 0
    assert adjust(rules, obs, 0, "CAMPFIRE", state, rest) == rest
