import gzip
import json
import runpy

import pytest

from scripts.ascension_search import entry
from scripts.browser.search import make_search
from scripts.model_versions import check_versions
from scripts.play_browser import NativeSearch, metadata
from scripts.seed_pages import bundle_students
from scripts.silent_spear import SOURCE, summarize, verify
from stsbot.a20.environment import Runs


@pytest.fixture(scope="module")
def source_row():
    path = SOURCE / "fast-rest_draft_craft-a0-681237-1024.jsonl.gz"
    with gzip.open(path, "rt") as f:
        return next(row for row in map(json.loads, f) if row["floor"] == 55)


def game_at(row, floor):
    game = Runs(1, 0, [int(row["game_seed"])], "silent", ascension=0)
    for action in row["actions"][: entry(row, floor, game.schema)]:
        game.step([action])
    return game


@pytest.mark.parametrize("floor", (54, 55))
def test_search_only_changes_shield_and_spear(source_row, tmp_path, floor):
    bundle_students(tmp_path)
    load = runpy.run_path(str(tmp_path / "policy.py"))["load_policy"]
    base = check_versions()["models"]["silent"]["search"]
    assert not base.get("spearSearch")
    game = game_at(source_row, floor)
    bridge = NativeSearch(game)
    obs = {k: v[0] for k, v in game.observe().items()}

    def decide(search):
        policy = load(
            metadata(game),
            "silent",
            tmp_path,
            previous=False,
            search=search,
            advance=bridge.advance,
        )
        return bridge.predict(policy, obs).get("search")

    original = decide(base)
    result = decide(dict(base, spearSearch=True))
    if floor == 54:
        assert original is None
        assert result["spearSearch"]
        assert (result["trials"], result["turns"]) == (base["trials"], base["turns"])
        assert obs["mask"][result["action"]]
    else:
        assert result and result == original
        assert "spearSearch" not in result


def test_trigger_uses_enemy_not_floor_and_allows_one_survivor(source_row):
    game = game_at(source_row, 54)
    meta = metadata(game)
    schema = game.schema
    obs = {k: v[0].copy() for k, v in game.observe().items()}
    settings = {"assist": True, "spearSearch": True, "trials": 1, "turns": 1}
    calls = []
    enemies = obs["monsters"][:, schema.col("monsters", "monster_id")]
    prior = int(obs["mask"].argmax())
    for hero in ("silent", "defect"):
        plan = make_search(meta, schema, settings, calls.append, None, None, hero)
        for name in ("SpireSpear", "SpireShield", "CorruptHeart"):
            enemies[:] = 0
            enemies[0] = meta["v"]["monster"].index(name)
            for ascension in (0, 1, 20):
                obs["scalars"][schema.col("scalars", "ascension")] = ascension
                calls.clear()
                plan(obs, prior)
                expected = hero == "silent" and not ascension and name != "CorruptHeart"
                assert bool(calls) == expected


def test_matched_changes_and_replay_rejection(source_row):
    fail = {"heart_start_hp": None, "heart_killed": 0}
    arrive = {"heart_start_hp": 17, "heart_killed": 0}
    win = {"heart_start_hp": 30, "heart_killed": 1}
    stats = summarize([{"base": fail, "spear": win}, {"base": win, "spear": arrive}])
    assert stats["kill"] == {"base": 1, "spear": 1, "gain": 1, "loss": 1, "p": 1.0}
    assert stats["heart"]["gain"] == 1 and stats["both_reached"] == 1
    assert stats["mean_hp_change_on_both"] == -13
    with pytest.raises(ValueError, match="Mismatched Spear entry"):
        verify([source_row], [dict(source_row, gate=1)])


def test_a0_heart_scoring_uses_the_heart_features_and_preserves_real_floor(source_row, monkeypatch):
    import numpy as np

    from stsbot.a20.combat_value import TurnFeatures

    game = game_at(source_row, 55)
    schema = game.schema
    meta = metadata(game)
    obs = {k: v[0].copy() for k, v in game.observe().items()}
    floor = schema.col("scalars", "floor")
    turn = schema.col("scalars", "turn")
    ascension = schema.col("scalars", "ascension")
    enemy = schema.col("monsters", "monster_id")
    seen = []

    def features(self, batch, rows):
        seen.extend(batch["scalars"][rows, floor].tolist())
        return np.zeros((len(rows), 3))

    monkeypatch.setattr(TurnFeatures, "__call__", features)

    def next_turn(request):
        batch = {k: np.repeat(v[None], len(request), axis=0) for k, v in obs.items()}
        batch["scalars"][:, turn] += 1
        batch["events"] = np.zeros((len(request), len(meta["columns"]["events"])), np.int32)
        batch["terminated"] = np.zeros(len(request), np.uint8)
        return b"".join(value.tobytes() for value in batch.values())

    for enabled, level, configured, monster, expected in [
        (False, 0, None, "CorruptHeart", 55),
        (True, 0, None, "CorruptHeart", 56),
        (True, 1, None, "CorruptHeart", 55),
        (True, 1, 1, "CorruptHeart", 56),
        (True, 2, 1, "CorruptHeart", 55),
        (True, 20, None, "CorruptHeart", 55),
        (True, 20, 20, "CorruptHeart", 55),
        (True, 0, None, "SpireSpear", 55),
    ]:
        seen.clear()
        obs["scalars"][ascension] = level
        obs["monsters"][0, enemy] = meta["v"]["monster"].index(monster)
        settings = {"assist": True, "a0Heart": enabled, "trials": 1, "turns": 1}
        if configured is not None:
            settings["silentAscension"] = configured
        plan = make_search(meta, schema, settings, next_turn, None, lambda x, prefix: x)
        result = plan(obs, int(obs["mask"].argmax()))
        assert set(seen) == {expected}
        assert result.get("a0Heart", False) == (expected == 56)
        assert obs["scalars"][floor] == 55
        assert obs["mask"][result["action"]]
