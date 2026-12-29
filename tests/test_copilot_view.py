import json
from pathlib import Path

import numpy as np
import pytest

from stsbot.a20.copilot_view import describe
from stsbot.a20.environment import Runs


@pytest.fixture(scope="module")
def replay():
    with Path("experiments/characters/ascent/silent.jsonl").open(encoding="utf-8") as f:
        log = json.loads(next(f))
    game = Runs(1, 2026, [int(log["game_seed"])], "silent", ascension=log["ascension"])
    views = {}
    for step, move in enumerate(log["actions"][:336]):
        obs = {k: v[0] for k, v in game.observe().items()}
        brief = describe(obs, game.schema)
        assert set(brief["legal"]) == set(np.flatnonzero(obs["mask"]))
        assert brief["legal"][move]
        json.dumps(brief)
        views[step] = brief
        if step == 9:
            hidden = {**obs, "scalars": obs["scalars"].copy()}
            hidden["scalars"][game.schema.col("scalars", "runic_dome")] = 1
            views["hidden"] = describe(hidden, game.schema)
        game.step([move])
    return views


def test_identity_costs_threat_and_public_information(replay):
    turn = replay[9]
    assert turn["hand"][0] == "Glass Knife cost=1"
    assert turn["legal"][2] == "PLAY[0] Glass Knife -> [0] Cultist"
    assert turn["incoming"] == 6
    assert "ATTACK 6x1" in turn["enemies"][0]
    assert "MON0 Poison 2" in turn["powers"]
    assert replay[159]["purpose"] == "DISCARD"
    assert replay[71]["legal"][78] == "USE_POTION[1] EntropicBrew"
    assert "deck" not in turn
    assert replay["hidden"]["incoming"] is None
    assert replay["hidden"]["enemies"][0].endswith("HIDDEN")
    assert "ATTACK" not in replay["hidden"]["enemies"][0]


def test_route_offer_and_inventory_decisions(replay):
    assert replay[1]["legal"][209] == "NEOW TRANSFORM_TWO_CARDS / CURSE"
    assert "green=2" in replay[4]["legal"][210]
    assert "elites=1-1" in replay[4]["legal"][210]
    assert replay[14]["offers"] == ["Outmaneuver", "All Out Attack", "Heel Hook"]
    assert sum(replay[14]["deck"].values()) == replay[14]["deck_size"] == 13
    assert replay[43]["legal"][208].startswith("Scrap Ooze choice=3 ")
    assert replay[74]["legal"][207] == "RestOption 19HP"
    assert replay[75]["purpose"] == "UPGRADE"
    assert "Wraith Form v2+" in replay[236]["deck"]
    assert replay[236]["legal"][209] == "BOSS_RELIC Sozu"
    assert replay[335]["legal"][124].endswith("Adrenaline 173G")
    assert replay[335]["legal"][207] == "BUY Boot 172G"
    assert replay[335]["legal"][213] == "SHOP_PURGE 75G"
