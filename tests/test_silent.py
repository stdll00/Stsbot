"""Exercise Silent drafting and scoring without depending on a random reward."""

import numpy as np

from stsbot.a20.environment import Runs
from stsbot.a20.silent import (
    AREA,
    BOSS,
    DRAFT,
    POISON,
    REMOVE,
    UPGRADE,
    SilentSearch,
    draft_order,
    poison_order,
    route,
)
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB, Tactics


def test_silent_persistent_damage_and_enemy_strength():
    game = Runs(6, 0, character="silent")
    search = SilentSearch(game)
    obs = game.observe()
    p = obs["powers"]
    p[:] = 0
    p[1, 0, :3] = [0, search.powers["Noxious Fumes"], 2]
    p[2, 0, :3] = [1, search.powers["Poison"], 5]
    p[3, 0, :3] = [1, search.powers["Strength"], 2]
    p[4, 0, :3] = [1, search.powers["Vulnerable"], 20]
    p[5, 0, :3] = [1, search.powers["Vulnerable"], 99]
    scores = search._potential(obs)
    assert scores[1] > scores[0] and scores[2] > scores[0] > scores[3]
    assert scores[4] == scores[5]


def test_adaptive_discount_only_for_a_lone_angry_enemy():
    game = Runs(4, 0, character="silent")
    search = SilentSearch(game)
    obs = game.observe()
    obs["monsters"][:] = 0
    obs["monsters"][:, 0, 0] = 1
    obs["monsters"][2, 1, 0] = 2
    p = obs["powers"]
    p[:] = 0
    p[:, 0, :3] = [1, search.powers["Strength"], 2]
    p[1:, 1, :3] = [1, search.powers["Angry"], 2]
    p[3, 0, 2] = -2
    old = search._potential(obs)
    search.adaptive = True
    np.testing.assert_allclose(search._potential(obs) - old, [0, 4, 0, 0])


def test_silent_draft_uses_the_deck_and_not_the_other_offers():
    assert set(DRAFT + POISON + AREA + UPGRADE) <= set(CARDS)
    assert set(BOSS) <= set(RELICS)
    assert "Accuracy" not in draft_order(set())
    assert "Accuracy" in draft_order({"Blade Dance"})
    game = Runs(1, 0, character="silent")
    rules = Tactics(game.schema, "silent", expedition=True, route=route)
    obs = game.observe()
    state = obs["scalars"][0]
    state[rules.s["floor"]] = 12
    catalyst, leg_sweep, deadly_poison = np.flatnonzero(VERB == "SELECT_CARD")[:3]
    obs["mask"][:] = 0
    obs["mask"][0, [catalyst, leg_sweep, deadly_poison]] = 1
    cards = obs["cards"][0]
    cards[:] = 0
    for action, name in [
        (catalyst, "Catalyst"),
        (leg_sweep, "Leg Sweep"),
        (deadly_poison, "Deadly Poison"),
    ]:
        cards[SOURCE[action], :2] = [CARDS.index(name), game.schema.code("loc", "OFFER_REWARD")]
    assert route(rules, obs, 0, "CARD_REWARD", state, catalyst) == deadly_poison
    cards[SOURCE[deadly_poison], 1] = game.schema.code("loc", "DECK")
    obs["mask"][0, deadly_poison] = 0
    assert route(rules, obs, 0, "CARD_REWARD", state, leg_sweep) == catalyst


def test_ascent_scores_wraith_form_and_large_poison_stacks():
    game = Runs(4, 0, character="silent")
    search = SilentSearch(game)
    obs = game.observe()
    powers = obs["powers"]
    powers[:] = 0
    powers[1, 0, :3] = [0, search.powers["IntangiblePlayer"], 2]
    powers[1, 1, :3] = [0, search.powers["Dexterity"], -2]
    powers[2, 0, :3] = [1, search.powers["Poison"], 20]
    powers[3, 0, :3] = [1, search.powers["Poison"], 60]
    prior = search._potential(obs)
    assert prior[1] < prior[0] and prior[2] == prior[3]
    search.ascent = True
    scores = search._potential(obs)
    assert scores[1] > scores[0] and scores[3] > scores[2]


def test_ascent_prioritizes_rare_defense_and_removes_curses():
    assert set(REMOVE) <= set(CARDS)
    assert set(poison_order({"Poisoned Stab"})) <= set(CARDS)
    assert "Noxious Fumes" not in poison_order({"Corpse Explosion"})
    assert "Bouncing Flask" not in poison_order({"Crippling Poison"})

    game = Runs(1, 0, character="silent")
    rules = Tactics(game.schema, "silent", expedition=True, route=route)
    rules.ascent = True
    obs = game.observe()
    state = obs["scalars"][0]
    catalyst, wraith, curse = np.flatnonzero(VERB == "SELECT_CARD")[:3]
    obs["mask"][:] = 0
    obs["mask"][0, [catalyst, wraith]] = 1
    cards = obs["cards"][0]
    cards[:] = 0
    cards[-1, :2] = [CARDS.index("Deadly Poison"), game.schema.code("loc", "DECK")]
    for action, name in [(catalyst, "Catalyst"), (wraith, "Wraith Form v2")]:
        cards[SOURCE[action], :2] = [CARDS.index(name), game.schema.code("loc", "OFFER_REWARD")]
    assert route(rules, obs, 0, "CARD_REWARD", state, catalyst) == wraith
    state[rules.s["select_purpose"]] = game.schema.code("select_purpose", "UPGRADE")
    assert route(rules, obs, 0, "DECK_SELECT", state, catalyst) == wraith
    obs["mask"][0, curse] = 1
    cards[SOURCE[curse], 0] = CARDS.index("Regret")
    state[rules.s["select_purpose"]] = game.schema.code("select_purpose", "REMOVE")
    assert route(rules, obs, 0, "DECK_SELECT", state, catalyst) == curse
