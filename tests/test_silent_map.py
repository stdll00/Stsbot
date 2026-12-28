import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest
from sts_env import train_seed
from sts_env._native import EnvEpisode

from scripts.silent_ascent import Choices
from scripts.silent_offers import learn_rewards, map_policy
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_map import PathView, SilentMap, design, recommend

ROOT = Path("experiments/silent-wave/offers")


@pytest.fixture(scope="module")
def replay():
    with gzip.open(ROOT / "wave3-681288-1024.jsonl.gz", "rt") as f:
        parents = [json.loads(next(f)) for _ in range(4)]
    schema = Runs(1, 0, character="silent", ascension=0).schema
    view = PathView(schema)

    def restore(step, index=0):
        parent = parents[index]
        assert int(parent["game_seed"]) == train_seed(681288, index, 0)
        episode = EnvEpisode(config_for("silent", ascension=0), int(parent["game_seed"]))
        for move in parent["actions"][:step]:
            assert not episode.step(move)
        obs = {k: v.copy() for k, v in episode.observation().items()}
        return view.describe(obs, 0), parent["actions"][step], {k: v[0] for k, v in obs.items()}

    return schema, view, restore


def test_public_paths_and_first_act_key(replay):
    schema, view, restore = replay
    row, prior, obs = restore(30)
    assert row["names"] == ["MONSTER", "EVENT"]
    assert [p[view.guard.green] for p in row["paths"]] == [1, 2]
    policy = {"columns": view.columns, "weights": {"room/EVENT": 1.0}, "margin": 0.04}
    assert SilentMap(schema, policy).choose(obs, prior) == prior
    assert recommend(dict(row, emerald_key=1), prior, policy) == row["choices"][1]
    assert recommend(dict(row, act=3), prior, policy) == prior
    assert recommend(row, 0, policy) == 0
    obs["scalars"][view.s["obs_overflow"]] = 1
    assert SilentMap(schema, policy).choose(obs, prior) == prior
    with pytest.raises(ValueError, match="columns"):
        SilentMap(schema, dict(policy, columns=view.columns[::-1]))


def test_path_features_and_margin_are_independent_of_future(replay):
    schema, view, restore = replay
    row, prior, obs = restore(60)
    assert row["names"] == ["REST", "EVENT"]
    x = design(row, view.columns)
    assert design(dict(row, worlds=[1], parent=42, prior=0, step=90), view.columns) == x
    assert x[0]["room/REST"] == 1
    assert "room/REST" not in x[1]
    policy = {"columns": view.columns, "weights": {"room/EVENT": 0.04}, "margin": 0.04}
    assert recommend(row, prior, policy) == prior
    policy["weights"]["room/EVENT"] = 0.041
    assert SilentMap(schema, policy).choose(obs, prior) == row["choices"][1]
    row["paths"][0].pop()
    with pytest.raises(ValueError):
        design(row, view.columns)


def test_map_fit_groups_one_run_and_centers_each_world(replay):
    _, view, restore = replay
    row, prior, _ = restore(60)
    lost = [15, 1, "DEATH", 0]
    won = [55, 4, "VICTORY", 1]
    row.update(prior=prior, worlds=[{"results": [lost, won]}], parent=0)
    policy = map_policy([row], view.columns, ridge=1, margin=0)
    assert recommend(row, prior, policy) == row["choices"][1]
    tied = dict(row, worlds=[{"results": [won, won]}])
    assert not any(map_policy([tied], view.columns)["weights"].values())
    balanced = dict(row, worlds=row["worlds"] + [{"results": [won, lost]}])
    assert not any(map_policy([balanced], view.columns)["weights"].values())
    rows = [deepcopy(row) for _ in range(8)] + [dict(tied, parent=i) for i in range(1, 5)]
    result = learn_rewards(rows, path_columns=view.columns)
    assert not result["cross_validation"].get("clear_gain")


def test_route_matches_saved_policy_after_the_early_elite_rule(replay):
    schema, view, restore = replay
    old, new = Choices(schema, "wave5"), Choices(schema, "wave6")
    policy = json.loads((ROOT / "map-model-681288.json").read_text(encoding="utf8"))["policy"]
    # In game 3 even the two treasure rooms have different paths beyond them.
    for index, step, change in ((0, 30, False), (3, 114, True), (3, 719, True)):
        row, prior, obs = restore(step, index)
        current = old.choose(obs, prior)
        expected = recommend(row, current, policy)
        assert new.choose(obs, prior) == expected
        assert (current != expected) == change
        obs["scalars"][view.s["ascension"]] = 20
        assert new.choose(obs, prior) == prior
