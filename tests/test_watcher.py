"""Watcher-specific choices keep the original legal action as a fallback."""

import numpy as np

from stsbot.a20.environment import Runs
from stsbot.a20.specialist import build
from stsbot.a20.tactics import BOSS_SWAP, CARDS, RELICS, SOURCE, VERB
from stsbot.a20.watcher import (
    CORE,
    CYCLE_UPGRADES,
    DAMAGE,
    DRAFT,
    PANDORA,
    REMOVE,
    SHOP_RELICS,
    SUPPORT,
    WatcherSearch,
)


def test_watcher_setup_scores_power_owner_and_stance():
    game = Runs(4, 19, character="watcher")
    search = WatcherSearch(game)
    obs = game.observe()
    obs["powers"][:] = 0
    obs["scalars"][:, search.s["hp"]] = 50
    obs["scalars"][:, search.s["stance"]] = [search.calm, search.wrath, search.calm, search.calm]
    obs["powers"][2, 0, :3] = [1, search.powers["BlockReturnPower"], 2]
    obs["powers"][3, 0, :3] = [0, search.powers["Vulnerable"], 2]
    value = search._potential(obs)
    assert value[2] > value[0] > value[1]
    assert value[3] <= value[0]


def test_watcher_only_takes_available_neow_swap_and_keeps_final_key_route():
    game = Runs(1, 19, character="watcher")
    rules, search = build(game)
    assert isinstance(search, WatcherSearch)
    assert set(DRAFT) <= set(CARDS)
    obs = game.observe()
    state = obs["scalars"][0]
    options = np.flatnonzero(VERB == "CHOOSE_OPTION")
    first, swap = options[:2]
    obs["mask"][:] = 0
    obs["mask"][0, first] = 1
    obs["options"][0, SOURCE[swap], 1] = BOSS_SWAP
    assert rules.route(rules, obs, 0, "NEOW", state, first) == first
    obs["mask"][0, swap] = 1
    assert rules.route(rules, obs, 0, "NEOW", state, first) == swap
    state[rules.s["act"]] = 3
    assert rules.route(rules, obs, 0, "MAP", state, swap) == swap


def test_ascent_forecasts_heart_opening_only_on_the_applicable_branch():
    game = Runs(2, 9, character="watcher")
    _, search = build(game, ascent=True)
    state = game.observe()["scalars"]
    s = search.s
    state[:, s["floor"]] = [56, 55]
    state[:, s["turn"]] = 2
    state[:, s["incoming_max"]] = 0
    owners = np.array([0, 0, 0, 0, 1])
    future = state[owners].copy()
    future[:, s["stance"]] = [search.calm, search.wrath, search.calm, search.wrath, search.wrath]
    future[:, s["draw_size"]] = [5, 5, 0, 0, 0]
    future[:, s["incoming_max"]] = [67, 135, 67, 0, 135]
    scores = search._forecast_cost({"scalars": future}, owners, np.ones(len(owners), dtype=bool))
    # Calm and a healthy draw pile make a bad second hand less costly.
    assert scores[0] < scores[1]
    assert scores[0] < scores[2]
    # A simulated Vault delays the actual first attack.
    assert scores[0] == scores[3]
    assert scores[4] == 0


def test_ascent_limits_duplicates_after_pandora_swap():
    game = Runs(1, 9, character="watcher")
    rules, _ = build(game, ascent=True)
    obs = game.observe()
    obs["mask"][:] = 0
    obs["cards"][:] = 0
    state = obs["scalars"][0]
    take, filler = np.flatnonzero(VERB == "SELECT_CARD")[:2]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    obs["mask"][0, [take, filler, skip]] = 1
    obs["relics"][0, 0, 0] = PANDORA
    cards = obs["cards"][0]
    cards[SOURCE[take], 0] = CARDS.index("MentalFortress")
    cards[SOURCE[filler], 0] = CARDS.index("BowlingBash")
    cards[-1, [0, 1, 3]] = [CARDS.index("Adaptation"), game.schema.code("loc", "DECK"), 1]
    cards[-2, [0, 1, 3]] = [CARDS.index("MentalFortress"), game.schema.code("loc", "DECK"), 1]
    assert rules.route(rules, obs, 0, "CARD_REWARD", state, filler) == take
    cards[-2, 3] = 2
    assert rules.route(rules, obs, 0, "CARD_REWARD", state, filler) == skip
    assert {*CORE, *CYCLE_UPGRADES, *REMOVE, *SUPPORT, *DAMAGE} <= set(CARDS)
    assert set(SHOP_RELICS) <= set(RELICS)
