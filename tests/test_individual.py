"""Character-specific GPU training paths also run on CPU in CI."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sts_env import eval_seed, train_seed

from stsbot.a20 import forecast_train, grouped_train, heart
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.forecast import FightFeatures
from stsbot.a20.student import Student
from stsbot.a20.tactics import VERB
from stsbot.a20.transfer import GroupedHead

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models/a20"


def test_fight_cost_counts_only_future_potions_and_resets_between_combats():
    game = Runs(8, 0, character="silent")
    obs, schema = game.observe(), game.schema
    state = obs["scalars"]
    state[:, schema.col("scalars", "decision_kind")] = schema.code("decision_kind", "COMBAT_TURN")
    state[:, schema.col("scalars", "turn")] = [0, 1, 1, 2, 2, 0, 1, 2]
    state[:, schema.col("scalars", "hp")] = [60, 60, 60, 57, 57, 50, 30, 10]
    actions = np.full(8, np.flatnonzero(VERB == "PLAY")[0])
    actions[[2, 7]] = np.flatnonzero(VERB == "USE_POTION")[0]
    rows, values = forecast_train.targets(obs, actions, schema)
    np.testing.assert_array_equal(rows, [1, 3, 6, 7])
    np.testing.assert_allclose(values * 10, [15, 7, 55, 35])
    _, victory = forecast_train.targets(obs, actions, schema, final_hp=8)
    np.testing.assert_allclose(victory * 10, [15, 7, 27, 7])


def test_training_rejects_evaluation_seeds_and_other_characters(tmp_path):
    record = {"character": "silent", "seed": eval_seed(9, 0), "actions": [0]}
    with pytest.raises(ValueError, match="Invalid training"):
        forecast_train.dataset([record], "silent")
    with pytest.raises(ValueError, match="Character mismatch"):
        forecast_train.dataset([record], "defect")
    with pytest.raises(ValueError, match="Evaluation seeds"):
        grouped_train._collect((record["seed"], tmp_path / "invalid.npz"))


@pytest.mark.parametrize("character", SEARCH_CHARACTERS)
def test_forecast_is_attached_only_to_its_own_adaptive_search(character, tmp_path):
    games = Runs(4, 1, character=character)
    old = Student.load(MODELS / character / "paired.npz", character)
    assert SmallPolicy(games, old, "adaptive").search.forecast is None
    new = Student.load(MODELS / character / "forecast.npz", character)
    for key, value in old.state_dict().items():
        torch.testing.assert_close(new.state_dict()[key], value)
    player = SmallPolicy(games, new, "adaptive")
    assert new.forecast is player.search.forecast is player.endgame[1].forecast
    assert SmallPolicy(games, new, "specialist").search.forecast is None
    obs = games.observe()
    features = FightFeatures(games.schema)
    x = features(obs, [2, 0])
    # Hashes, hidden rows and draw-pile order cannot enter the value estimate.
    visible = {k: obs[k].copy() for k in features.tables}
    visible["cards"] = visible["cards"][:, ::-1]
    np.testing.assert_array_equal(features(visible, [2, 0]), x)
    path = tmp_path / "model.npz"
    new.save(path)
    loaded = Student.load(path, character)
    assert loaded.forecast.scale == new.forecast.scale
    np.testing.assert_allclose(new.forecast.cost(x), loaded.forecast.cost(x))
    with pytest.raises(ValueError, match="Character mismatch"):
        Student.load(path, "ironclad")


def test_fit_and_select_best_validation_epoch_on_cpu():
    data = torch.randn(64, 5), torch.randn(64)
    validation = torch.randn(20, 5), torch.randn(20)
    model, metrics = forecast_train.fit(data, validation, 3, "cpu")
    error = (model(validation[0]) - validation[1]).abs().mean().item() * 10
    assert error == pytest.approx(min(metrics["validation_mae"]))


def test_end_to_end_training_keeps_two_distinct_models(tmp_path):
    records = []
    for index in range(2):
        seed = int(train_seed(32, 0, index))
        game = Runs(1, 0, [seed], "watcher")
        actions = []
        for _ in range(3000):
            actions.append(int(game.observe()["mask"][0].argmax()))
            if game.step(actions[-1:])["terminated"][0]:
                break
        records.append(
            {
                "character": "watcher",
                "seed": seed,
                "actions": actions,
                "teacher": "adaptive",
                **game.result(0),
            }
        )
    path = tmp_path / "games.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    forecast_train.train(tmp_path, "watcher", 2, 1, 1, 32, "cpu", True, 1)
    frozen = Student.load(tmp_path / "forecast.npz", "watcher")
    updated = Student.load(tmp_path / "individual.npz", "watcher")
    torch.testing.assert_close(frozen.forecast.state_dict(), updated.forecast.state_dict())
    assert not torch.equal(frozen.policy[1].weight, updated.policy[1].weight)
    with pytest.raises(ValueError, match="Unexpected training seeds"):
        forecast_train.train(tmp_path, "watcher", 2, 1, 1, 33, "cpu", True, 1)


def test_grouped_projection_routing_roundtrip_and_ties(tmp_path):
    x = torch.eye(2).repeat(16, 1)
    matrices = torch.stack([torch.eye(2), -torch.eye(2), torch.zeros(2, 2)])
    left, right = grouped_train.fit(x, x @ matrices, rank=2)
    torch.testing.assert_close(left @ right, matrices)
    model = GroupedHead(torch.tensor([2, 1]), left, right)
    path = tmp_path / "grouped.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as z:
        loaded = GroupedHead.load(z)
    choices = np.array([1.0, 0.0], dtype=np.float32), np.eye(2, dtype=np.float32), np.array([5, 2])
    assert loaded.pick(1, *choices, combat=True) == 5
    assert loaded.pick(1, *choices, combat=False) == 2
    assert loaded.pick(0, *choices, combat=False) == 2
    with pytest.raises(ValueError, match="rank"):
        grouped_train.fit(x, x @ matrices, rank=3)


def test_bundled_models_match_training_metadata():
    reports = json.loads((ROOT / "experiments/individual/training.json").read_text())
    for character, report in reports.items():
        path = ROOT / report["checkpoint"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == report["sha256"]
        assert heart.is_transfer(path, character) == (character == "ironclad")
        if character in SEARCH_CHARACTERS:
            policy = report["policy"]
            combined = ROOT / policy["checkpoint"]
            assert hashlib.sha256(combined.read_bytes()).hexdigest() == policy["sha256"]
            forecast = Student.load(path, character)
            updated = Student.load(combined, character)
            torch.testing.assert_close(
                forecast.forecast.state_dict(), updated.forecast.state_dict()
            )
            assert updated.forecast.scale == forecast.forecast.scale == report["scale"]
