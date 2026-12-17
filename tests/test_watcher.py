"""Watcher-specific choices keep the original legal action as a fallback."""

import numpy as np

from stsbot.a20.environment import Runs
from stsbot.a20.specialist import build
from stsbot.a20.tactics import CARDS, SOURCE, VERB
from stsbot.a20.watcher import BOSS_SWAP, DRAFT, WatcherSearch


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
