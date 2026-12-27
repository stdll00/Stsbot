import runpy
from copy import deepcopy

import pytest

from scripts.ascension_replay import LIVE
from scripts.ascension_search import controls
from scripts.model_versions import check_versions, v17_model
from scripts.play_browser import NativeSearch, metadata
from scripts.seed_pages import bundle_students
from stsbot.a20.environment import Runs
from stsbot.a20.silent_boss import boss_release, make_boss


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    folder = tmp_path_factory.mktemp("silent-boss")
    bundle_students(folder)
    load = runpy.run_path(str(folder / "policy.py"))["load_policy"]
    return folder, load, controls(LIVE / "silent-a0.jsonl.gz", "silent", 0)


def test_boss_configuration_is_isolated():
    info = check_versions()
    for release in (info["models"]["silent"], v17_model(info, "silent")):
        before = deepcopy(release)
        city = boss_release(release, (2,))["search"]
        single = boss_release(release, (3,))["search"]
        assert city["city"]["retry"] and "singleBoss" not in city
        assert single["singleBoss"]["turns"] == 1
        assert single.get("city") == before["search"].get("city")
        assert single["turns"] == city["turns"] == before["search"]["turns"]
        assert release == before
        with pytest.raises(ValueError):
            boss_release(release, (4,))


def setup(workspace, row, previous, acts):
    folder, load, _ = workspace
    info = check_versions()
    base = v17_model(info, "silent") if previous else info["models"]["silent"]
    game = Runs(1, 2026, [int(row["game_seed"])], "silent", ascension=0)
    bridge = NativeSearch(game)
    policy = load(
        metadata(game),
        "silent",
        folder,
        previous=previous,
        search=boss_release(base, acts)["search"],
        advance=bridge.advance,
    )
    wrapped = make_boss(game, policy, acts)

    def choose():
        obs = {k: v[0] for k, v in game.observe().items()}
        return bridge.predict(wrapped, obs)["search"]

    return game, choose


@pytest.mark.parametrize("previous", [True, False])
def test_city_retry_does_not_require_restarting_the_encounter(workspace, previous):
    row = workspace[2][49]
    game, choose = setup(workspace, row, previous, (2,))
    for i, action in enumerate(row["actions"][:-1]):
        if i == 392:
            assert not choose()["encounter"]["active"]
        game.step([action])
    decision = choose()
    assert not decision["encounter"]["active"]
    assert decision["silent_boss"] == 2 and decision["action"] == 1
    step = game.step([decision["action"]])
    assert step["events"][0, game.schema.col("events", "boss_won")]


@pytest.mark.parametrize("previous", [True, False])
def test_single_boss_only_changes_act_three(workspace, previous):
    row = workspace[2][1]
    game, choose = setup(workspace, row, previous, (3,))
    floor = game.schema.col("scalars", "floor")
    for action in row["actions"]:
        if game.observe()["scalars"][0, floor] == 50:
            decision = choose()
            assert decision["silent_boss"] == 3
            assert decision["singleBoss"] and decision["turns"] == 1
            assert decision["trials"] == (2 if previous else 4)
            assert game.observe()["mask"][0, decision["action"]]
            return
        game.step([action])
    pytest.fail("Expected a floor 50 boss")
