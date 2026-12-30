import json
from pathlib import Path

import numpy as np
import pytest
from sts_env import eval_seed

from stsbot.a20.copilot_gate import Gate
from stsbot.a20.copilot_view import NAMES
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, SOURCE


@pytest.fixture(scope="module")
def screens():
    path = Path("experiments/characters/ascent/silent.jsonl")
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    game = Runs(1, 2026, [int(row["game_seed"])], "silent", ascension=20)
    saved = {}
    for step, move in enumerate(row["actions"][:337]):
        if step in (0, 1, 4, 9, 14, 40, 71, 236, 334, 335, 336):
            saved[step] = {k: v[0].copy() for k, v in game.observe().items()}
        game.step([move])
    return Gate(game.schema), saved


def review(gate, obs, proposal, previous=()):
    assert obs["mask"][proposal]
    scores = dict.fromkeys(np.flatnonzero(obs["mask"]), 0.0)
    scores[proposal] = 1.0
    return gate.reason(obs, proposal, scores, previous)


def test_mandatory_screens_and_routine_play(screens):
    gate, obs = screens
    assert review(gate, obs[0], 207) is None
    assert review(gate, obs[1], 209) == "neow"
    assert review(gate, obs[9], 2) is None
    assert review(gate, obs[14], 240) is None
    assert review(gate, obs[236], 209) == "boss_relic"
    # Single proceed plus a usable potion.
    assert review(gate, obs[71], 239) is None


def test_stop_on_inventory_not_before_and_only_once(screens):
    gate, obs = screens
    assert review(gate, obs[334], 207) is None
    assert review(gate, obs[335], 124) == "shop"
    assert review(gate, obs[336], 213, [{"floor": 24, "turn": 0, "reason": "shop"}]) is None


def test_neow_transform_preserves_neutralize():
    game = Runs(1, 2026, [int(eval_seed(628735, 17))], "silent", ascension=17)
    game.step([207])
    game.step([209])
    obs = {k: v[0] for k, v in game.observe().items()}
    gate = Gate(game.schema)
    assert CARDS[obs["cards"][SOURCE[122], 0]] == "Neutralize"
    assert review(gate, obs, 122) == "protect_card"
    assert review(gate, obs, 123) is None


def test_threat_rechecks_and_hidden_intent(screens):
    gate, saved = screens
    obs = {k: v.copy() for k, v in saved[9].items()}
    state = obs["scalars"]
    state[gate.s["hp"]] = 6
    prior = [{"floor": 1, "turn": 2, "reason": "heavy_attack"}]
    assert review(gate, obs, 2, prior) == "lethal_threat"
    prior.append({"floor": 1, "turn": 2, "reason": "lethal_threat"})
    assert review(gate, obs, 2, prior) is None
    state[gate.s["runic_dome"]] = 1
    assert review(gate, obs, 2) is None
    state[gate.s["runic_dome"]] = 0
    state[gate.s["block"]] = 6
    assert review(gate, obs, 2) is None


def test_build_and_contested_support(screens):
    gate, saved = screens
    obs = {k: v.copy() for k, v in saved[14].items()}
    obs["cards"][SOURCE[121], 0] = CARDS.index("Catalyst")
    assert review(gate, obs, 240) == "build_card"
    obs["cards"][SOURCE[121], 0] = CARDS.index("Footwork")
    assert review(gate, obs, 240) is None
    assert (
        gate.reason(obs, 240, {121: 0.46, 122: 0.01, 123: 0.03, 240: 0.5}, []) == "contested_card"
    )
    assert (
        gate.reason(obs, 240, {121: 0.96, 122: 0.01, 123: 0.01, 240: 0.02}, []) == "contested_card"
    )


def test_any_enemy_with_poison_can_matter(screens):
    gate, saved = screens
    obs = {k: v.copy() for k, v in saved[9].items()}
    obs["scalars"][gate.s["room_kind"]] = gate.enums["room_symbol"].index("ELITE")
    obs["cards"][SOURCE[2], 0] = CARDS.index("Catalyst")
    obs["powers"][:] = 0
    poison = NAMES["power"].index("Poison")
    obs["powers"][0, :3] = [1, poison, 23]
    obs["powers"][1, :3] = [2, poison, 1]
    assert review(gate, obs, 2) == "poison_timing"
    obs["powers"][0, 2] = 5
    assert review(gate, obs, 2) is None


def test_route_risk_looks_beyond_next_room(screens):
    gate, saved = screens
    obs = {k: v.copy() for k, v in saved[4].items()}
    elite, room = gate.path["end_elite_min"], gate.path["symbol"]
    rooms = gate.enums["room_symbol"]
    obs["paths"][1:, room] = rooms.index("REST")
    obs["paths"][1, room] = rooms.index("ELITE")
    obs["paths"][1:, elite] = 0
    obs["paths"][1, elite] = 1
    assert review(gate, obs, 207) == "elite_route"
    assert review(gate, obs, 208) is None
    obs["paths"][1, room] = rooms.index("REST")
    assert review(gate, obs, 207) is None
    obs["scalars"][gate.s["hp"]] = 1
    assert review(gate, obs, 207) == "elite_route"
    obs["paths"][1:, elite] = 1
    assert review(gate, obs, 207) is None


def test_first_poison_and_heart_opening(screens):
    gate, saved = screens
    obs = {k: v.copy() for k, v in saved[14].items()}
    deck = obs["cards"][:, 1] == gate.enums["loc"].index("DECK")
    obs["cards"][deck, 0] = CARDS.index("Catalyst")
    obs["cards"][SOURCE[122], 0] = CARDS.index("Deadly Poison")
    assert review(gate, obs, 240) == "first_poison"
    obs = {k: v.copy() for k, v in saved[9].items()}
    obs["scalars"][gate.s["act"]] = 4
    obs["scalars"][gate.s["turn"]] = 1
    obs["scalars"][gate.s["decision_kind"]] = gate.enums["decision_kind"].index("HAND_SELECT")
    assert review(gate, obs, 2) == "act4_opening"
    prior = [{"floor": 1, "turn": 1, "reason": "act4_opening"}]
    assert review(gate, obs, 2, prior) is None


def test_burst_cannot_silently_lose_its_payoff_after_an_earlier_review(screens):
    gate, saved = screens
    obs = {k: v.copy() for k, v in saved[9].items()}
    obs["scalars"][gate.s["decision_kind"]] = gate.enums["decision_kind"].index("HAND_SELECT")
    obs["scalars"][gate.s["select_purpose"]] = gate.enums["select_purpose"].index("DISCARD")
    obs["mask"][:] = 0
    obs["mask"][[111, 112]] = 1
    obs["cards"][SOURCE[111], 0] = CARDS.index("Blade Dance")
    obs["cards"][SOURCE[112], 0] = CARDS.index("Defend_G")
    obs["powers"][0, :3] = [0, NAMES["power"].index("Burst"), 1]
    prior = [{"floor": 1, "turn": 2, "reason": "lethal_threat"}]
    assert review(gate, obs, 112, prior) is None
    assert review(gate, obs, 111, prior) == "combo_discard"
    prior.append({"floor": 1, "turn": 2, "reason": "combo_discard"})
    assert review(gate, obs, 111, prior) is None
