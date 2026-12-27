import gzip
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.silent_credit_eval import cleared
from scripts.silent_credit_train import Simulator
from scripts.silent_plans import LivePlans, alternatives, play_changes, points, restore
from scripts.silent_summit_report import verify_runs
from stsbot.a20.environment import Runs
from stsbot.a20.silent_lethal import POWER
from stsbot.a20.silent_plans import FLOORS, BossPlans, fit, recommend


@pytest.fixture(scope="module")
def sample():
    path = Path("experiments/silent-summit/fast-rest_draft_craft-a0-681235-1024.jsonl.gz")
    with gzip.open(path) as f:
        rows = list(map(json.loads, islice(f, 10)))
    return Runs(1, 0, character="silent", ascension=0).schema, rows


@pytest.mark.parametrize(
    ("boss", "i", "t", "window"),
    [("Champ", 9, 439, "timing"), ("Automaton", 1, 551, "beam"), ("Time Eater", 1, 922, "clock")],
)
def test_first_public_choice_and_resampled_siblings(sample, boss, i, t, window):
    schema, rows = sample
    parent, case = next(points(schema, rows, FLOORS[boss], {boss}, 2))
    assert (case["index"], case["step"], case["reason"]) == (i, t, window)
    assert case["prior"] == rows[i]["actions"][t]
    assert case["moves"] == np.flatnonzero(parent.observation()["mask"][0]).tolist()
    cases = []
    jobs = list(alternatives([(parent, case)], cases))
    assert cases == [case]
    n = len(case["moves"])
    assert len(jobs) == 2 * n and jobs[0][0] is not jobs[n][0]
    for k in range(2):
        for j in range(n):
            world, action, wins, trial = jobs[k * n + j]
            assert trial == k and action == case["moves"][j] and wins is case["won"][j]
            assert world is jobs[k * n][0] and world is not parent
            assert world.observation()["mask"][0, action]


def test_poison_can_trigger_execute_setup_early(sample):
    schema, rows = sample
    policy = BossPlans(schema)
    obs = restore(rows[9], 439).observation()
    obs["monsters"][0, 0, 3:5] = [310, 420]
    obs["powers"][:] = 0
    assert policy.window(obs, 0) is None
    obs["powers"][0, 0, :3] = [1, POWER.index("Poison"), 50]
    assert policy.window(obs, 0) == "execute"
    obs["scalars"][0, policy.s["ascension"]] = 20
    assert policy.window(obs, 0) is None


def test_threat_uses_visible_damage_after_block_only(sample):
    schema, rows = sample
    policy = BossPlans(schema, threat=True)
    obs = restore(rows[9], 439).observation()
    state, s = obs["scalars"][0], policy.s
    state[s["hp"]], state[s["block"]] = 12, 8
    state[s["runic_dome"]] = 0
    state[s["incoming_max"]] = 19
    assert policy.window(obs, 23) is None
    state[s["incoming_max"]] = 20
    assert policy.window(obs, 23) == "threat"
    state[s["runic_dome"]] = 1
    assert policy.window(obs, 23) is None
    state[s["runic_dome"]] = 0
    state[s["obs_overflow"]] = 1
    assert policy.window(obs, 23) is None
    assert fit([], 3, threat=True)["Collector"]["minimum"] == 4


def test_incomplete_determinization_leaves_no_jobs():
    class Refusal:
        def copy(self):
            return self

        def determinize(self, seed):
            if seed == 2:
                raise ValueError("no faithful hidden intent")

    cases = []
    assert list(alternatives([(Refusal(), {"seeds": [1, 2]})], cases)) == []
    assert cases == []


def test_no_future_information_and_no_switch_on_ties():
    case = {"moves": [0, 8, 15], "won": [[1, 0, 1], [0, 1, 1], [1, 1, 0]], "prior": 15, "delta": -1}
    assert recommend(case) == (15, 0)
    case["won"][1][0] = 1
    assert recommend(case) == (8, 1)
    assert recommend(case, unique=True) == (8, 1)
    case["delta"] = 1
    assert recommend(case, 2) == (15, 1)
    case["won"][0][1] = 1
    assert recommend(case) == (0, 1)
    assert recommend(case, unique=True) == (15, 1)
    case["won"][0][0] = None
    with pytest.raises(ValueError):
        recommend(case)


def test_minimum_is_fitted_per_boss_and_abstains_if_net_gain_is_zero():
    train = [
        {"boss": "Champ", "delta": 1, "margin": 2},
        {"boss": "Champ", "delta": -1, "margin": 1},
        {"boss": "Time Eater", "delta": -1, "margin": 3},
        {"boss": "Time Eater", "delta": 1, "margin": 3},
    ]
    rule = fit(train, 3)
    assert rule["Champ"]["minimum"] == 2
    assert rule["Automaton"]["minimum"] == rule["Time Eater"]["minimum"] == 4


@pytest.mark.parametrize(
    "mode, panels",
    [
        ("", [(681236, 1024), (681261, 512), (681262, 512)]),
        ("threat", [(681237, 1024), (681262, 512)]),
        ("unique", [(681262, 512)]),
    ],
)
def test_recorded_decisions_reconstruct_fitted_policy_and_paired_outcomes(mode, panels):
    root = Path("experiments/silent-plans") / mode
    unique = mode == "unique"

    def read(filename):
        with gzip.open(root / filename) as stream:
            return list(map(json.loads, stream))

    info = json.loads((root / "policy.json").read_text(encoding="utf8"))
    train = read(("../" if unique else "") + f"decisions-{info['seed']}.jsonl.gz")
    assert fit(train, info["trials"], threat=mode == "threat") == info["policy"]
    for seed, n in panels:
        assert seed != info["seed"]
        parent = ("../" if mode else "") + ("../silent-summit/" if n == 1024 else "")
        old = read(f"{parent}fast-rest_draft_craft-a0-{seed}-{n}.jsonl.gz")
        new = read(("unique-" if unique else "") + f"plans-{seed}.jsonl.gz")
        changes = [[] for _ in range(n)]
        credits = [0] * n
        for case in read(f"decisions-{seed}.jsonl.gz"):
            index, step = case["index"], case["step"]
            minimum = info["policy"][case["boss"]]["minimum"]
            assert recommend(case, minimum, unique=unique) == (case["action"], case["margin"])
            assert new[index]["actions"][step] == case["action"]
            if case["prior"] != case["action"]:
                changes[index].append([step, case["prior"], case["action"]])
            credits[index] += case["clear_delta"]
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            assert a["game_seed"] == b["game_seed"]
            assert changes[i] == b["interventions"].get("combat", [])
            first = changes[i][0][0] if changes[i] else len(a["actions"])
            assert a["actions"][:first] == b["actions"][:first]
            assert credits[i] == int(cleared(b)) - int(cleared(a))


@torch.inference_mode()
def test_live_plan_handles_a_new_game_and_replays_one_intervention(sample, tmp_path):
    schema, rows = sample
    row = rows[1]
    t = 922
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"trials": 2, "policy": {"Time Eater": {"minimum": 1}}}))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        plan = LivePlans(schema, policy, "cpu")
        obs = restore(row, t).observation()
        old = row["actions"][t]
        seed = int(row["game_seed"])
        move = plan.choose(obs, old, seed, row["actions"][:t])
        assert obs["mask"][0, move] and plan.log[0]["step"] == t
        assert all(None not in r for r in plan.log[0]["won"])
        assert plan.choose(obs, old, seed, []) == old and len(plan.log) == 1
        sim = Simulator(SimpleNamespace(seed=10, batch=2, device="cpu"))
        action = next(a for a in plan.log[0]["moves"] if a != old)
        changed = play_changes(sim, rows, [{"index": 1, "step": t, "prior": old, "action": action}])
        assert changed[0] is rows[0] and changed[1]["actions"][:t] == row["actions"][:t]
        assert changed[1]["actions"][t] == action
        verify_runs([changed[1]])
    finally:
        torch.set_num_threads(threads)
