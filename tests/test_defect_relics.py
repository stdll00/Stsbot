import gzip
import json

import numpy as np
import pytest

from scripts.defect_relics import fit, forks
from stsbot.a20.defect_act1 import CAMP, MONSTERS, DefectAct1, SplitSearch, boss_relic
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB


def test_compare_both_alternatives_and_shrink():
    rows = [
        {"game_seed": seed, "relic": name, "clear": won}
        for seed, results in enumerate([(True, False, False), (False, True, False)])
        for name, won in zip(("x", "y", "z"), results, strict=True)
    ]
    assert fit(rows) == pytest.approx({"x": 0.5 / 42, "y": 0.5 / 42, "z": -1 / 42}, abs=1e-6)
    with pytest.raises(ValueError, match="three distinct"):
        fit(rows[:-1])


def test_relic_forks_preserve_potion_and_original_approach():
    with gzip.open("experiments/defect-act1/credit.jsonl.gz", "rt") as f:
        r = next(row for row in map(json.loads, f) if row["index"] == 392)
    branch = next(b for b in r["branches"] if b["action"] == r["prior"])
    actions = r["actions"] + branch["actions"]
    children = forks([{"game_seed": r["game_seed"], "actions": actions}])
    assert {c["action"] for c in children} == {207, 208, 209}
    for c in children:
        assert c["actions"][:-1] == actions[:-2]
        assert VERB[c["actions"][-2]] == "USE_POTION"


def test_healthy_camp_and_relic_respect_mask_and_potion_use():
    game = Runs(4, 0, character="defect")
    policy = DefectAct1(game)
    obs = game.observe()
    state = obs["scalars"]
    s = policy.boss.s
    state[:, s["act"]] = [1, 2, 1, 3]
    state[:, s["decision_kind"]] = game.schema.code("decision_kind", "CAMPFIRE")
    state[:, s["max_hp"]] = 75
    state[:, s["hp"]] = [61, 60, 75, 75]
    obs["mask"][:] = 0
    obs["mask"][:, 207:209] = 1
    obs["mask"][2, 208] = 0
    obs["options"][:, :2, 1] = [CAMP.index("RestOption"), CAMP.index("SmithOption")]
    actions = np.full(4, 207)
    policy.prepare(obs, np.ones(4, bool), actions)
    assert actions.tolist() == [208, 207, 207, 207]
    obs["options"][0, :2, 1] = [RELICS.index("Calling Bell"), RELICS.index("Fusion Hammer")]
    assert boss_relic(obs, 0, 207, {"Fusion Hammer": 0.1}) == 208
    assert boss_relic(obs, 0, 207, {"Fusion Hammer": 0.02}) == 207
    obs["mask"][0, 71] = 1
    assert boss_relic(obs, 0, 71, {"Fusion Hammer": 0.1}) == 71


def test_upgrades_do_not_replace_removal_or_confirmation():
    game = Runs(3, 0, character="defect")
    policy = DefectAct1(game)
    obs = game.observe()
    s = policy.boss.s
    obs["scalars"][:, s["act"]] = 1
    obs["scalars"][:, s["decision_kind"]] = game.schema.code("decision_kind", "DECK_SELECT")
    obs["scalars"][:, s["select_purpose"]] = [
        game.schema.code("select_purpose", name) for name in ("UPGRADE", "REMOVE", "UPGRADE")
    ]
    obs["mask"][:] = 0
    obs["mask"][:, 121:123] = 1
    obs["mask"][2, 239] = 1
    obs["cards"][:, SOURCE[121], 0] = CARDS.index("Zap")
    obs["cards"][:, SOURCE[122], 0] = CARDS.index("Defragment")
    actions = np.array([121, 121, 239])
    policy.prepare(obs, np.ones(3, bool), actions)
    assert actions.tolist() == [122, 121, 239]


def test_slam_search_only_reconsiders_blocks_or_passing_before_split():
    game = Runs(5, 0, character="defect")
    planner = SplitSearch(game)
    obs = game.observe()
    obs["monsters"][:, 0, 0] = MONSTERS.index("SlimeBoss")
    obs["monsters"][4, 0, 0] = MONSTERS.index("AcidSlime_L")
    obs["scalars"][:, planner.s["incoming_max"]] = [38, 38, 38, 0, 38]
    play = np.flatnonzero(VERB == "PLAY")[0]
    end = np.flatnonzero(VERB == "END_TURN")[0]
    obs["cards"][:, SOURCE[play], planner.block] = [5, 0, 0, 5, 5]
    actions = np.array([play, play, end, play, end])
    assert planner.needed(obs, np.ones(5, bool), actions).tolist() == [
        True,
        False,
        True,
        False,
        False,
    ]
