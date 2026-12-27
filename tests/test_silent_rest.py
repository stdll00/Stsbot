import pytest
from sts_env import replay_episodes

from scripts.silent_credit_eval import ROOT, panel
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_rest import SilentRest
from stsbot.a20.tactics import MARK_OF_THE_BLOOM, SOURCE


@pytest.fixture(scope="module")
def fixture():
    runs = panel(ROOT, "live", 0, 681205, 256, None)
    schema = Runs(1, 0, character="silent", ascension=0).schema
    rule = SilentRest(schema)

    def replay(index, step):
        row = runs[index]
        actions = row["actions"]
        state = replay_episodes(
            config_for("silent", ascension=0),
            [int(row["game_seed"])],
            actions,
            [0, len(actions)],
            [step],
            num_threads=1,
        )[0][0]
        return {k: v[0].copy() for k, v in state.observation().items()}, actions[step]

    return schema, rule, replay


def test_healthy_route_keeps_the_burning_elite_reachable(fixture):
    schema, rule, replay = fixture
    obs, prior = replay(1, 86)
    move = rule.choose(obs, prior)
    assert obs["mask"][move] and move != prior
    assert rule.room[obs["paths"][SOURCE[move] + 1, rule.p["symbol"]]] == "EMERALD"
    assert SilentRest(schema, emerald=False).choose(obs, prior) == prior
    obs["scalars"][rule.s["hp"]] = 12
    assert rule.choose(obs, prior) == prior


def test_early_recall_requires_spare_health_and_a_heart_run(fixture):
    schema, rule, replay = fixture
    obs, prior = replay(0, 150)
    move = rule.choose(obs, prior)
    assert obs["mask"][move] and move != prior
    assert rule.camp[obs["options"][SOURCE[move], 1]] == "RecallOption"
    assert SilentRest(schema, ruby=False).choose(obs, prior) == prior
    obs["scalars"][rule.s["final_act"]] = 0
    assert rule.choose(obs, prior) == prior
    obs["scalars"][rule.s["final_act"]] = 1
    obs["scalars"][rule.s["hp"]] = 20
    assert rule.choose(obs, prior) == prior


def test_heal_before_the_final_fire_without_spending_the_last_key_opportunity(fixture):
    _, rule, replay = fixture
    obs, prior = replay(3, 696)
    move = rule.choose(obs, prior)
    assert obs["mask"][move] and move != prior
    assert rule.camp[obs["options"][SOURCE[move], 1]] == "RestOption"
    obs["relics"][0, 0] = MARK_OF_THE_BLOOM
    assert rule.choose(obs, prior) == prior
    obs, prior = replay(11, 747)
    assert rule.camp[obs["options"][SOURCE[prior], 1]] == "RecallOption"
    assert rule.choose(obs, prior) == prior


def test_act_three_safe_route_is_only_used_after_emerald(fixture):
    _, rule, replay = fixture
    obs, prior = replay(8, 698)
    move = rule.choose(obs, prior)
    assert obs["mask"][move] and move != prior
    assert rule.room[obs["paths"][SOURCE[prior] + 1, rule.p["symbol"]]] == "ELITE"
    assert rule.room[obs["paths"][SOURCE[move] + 1, rule.p["symbol"]]] == "MONSTER"
    obs["scalars"][rule.s["emerald_key"]] = 0
    assert rule.choose(obs, prior) == prior
