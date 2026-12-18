import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sts_env import eval_seed

from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs
from stsbot.a20.long_train import Trainer, returns, reward
from stsbot.a20.student import Student


def test_gae_stops_at_reset_and_bootstraps_only_the_unfinished_slot():
    rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    done = torch.tensor([[True, False], [False, True]])
    value = torch.tensor([[2.0, 1.0], [1.0, 5.0]])
    adv, targets = returns(rewards, done, value, torch.tensor([6.0, 9.0]), gamma=0.5, lam=1.0)
    torch.testing.assert_close(targets, torch.tensor([[1.0, 4.0], [6.0, 4.0]]))
    torch.testing.assert_close(adv, targets - value)


def test_heart_reward_ignores_stale_episode_stats():
    games = Runs(4, 1)
    step = games.step(games.observe()["mask"].argmax(axis=1))
    step["events"][:] = 0
    step["terminated"][:] = [False, True, True, True]
    step["ep_stats"][:, games.schema.col("ep_stats", "heart_killed")] = [1, 1, 0, 0]
    step["ep_stats"][:, games.schema.col("ep_stats", "forfeit_keys")] = [1, 0, 0, 1]
    np.testing.assert_allclose(reward(step, games.schema), [0, 6, -0.8, -0.8])
    np.testing.assert_allclose(reward(step, games.schema, "heart"), [0, 8, -1.2, -3.2])


@pytest.mark.parametrize("character", SEARCH_CHARACTERS)
def test_refinement_initial_policy_update_and_checkpoint(character, tmp_path):
    trainer = Trainer(character, tmp_path, 4321, 8, 1, 8, device="cpu")
    original = Student.load(Path("models/a20") / character / "individual.npz", character)
    obs = trainer.games.observe()
    x = trainer.encode(obs)
    with torch.no_grad():
        old, _ = original(original.encoder(trainer.games.schema)(obs))
        new, _ = trainer.model(x)
        torch.testing.assert_close(new.argmax(1), old.argmax(1))
        assert (new[x.actions < 0] == -1e9).all()

    metrics = trainer.update(0.5)
    assert metrics["decisions"] == 64
    assert trainer.model.refine.delta[-1].weight.count_nonzero()
    trainer.checkpoint(metrics, 1)
    meta = json.loads((trainer.folder / "latest.json").read_text())
    path = trainer.folder / meta["checkpoint"]
    model = Student.load(path, character)
    for k, w in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[k], w, rtol=0, atol=0)
    torch.testing.assert_close(model(x), trainer.model(x))
    torch.testing.assert_close(
        model.encoder(trainer.games.schema)(trainer.games.observe()),
        trainer.encode(trainer.games.observe()),
    )
    with pytest.raises(ValueError, match="Character mismatch"):
        Student.load(path, "ironclad")


def test_rollout_rejects_evaluation_seeds(tmp_path):
    trainer = Trainer("silent", tmp_path, 3, 1, 1, 1, device="cpu")
    trainer.games = Runs(1, 2, [int(eval_seed(42, 0))], "silent")
    with pytest.raises(RuntimeError, match="Evaluation seed"):
        trainer.rollout()


def test_warm_start_has_independent_weights_and_lower_learning_rate(tmp_path):
    base = Trainer("watcher", tmp_path / "base", 100, 8, 1, 8, device="cpu")
    base.model.save(base.folder / "refined.npz")
    other = Trainer(
        "watcher", tmp_path / "other", 101, 8, 1, 8, device="cpu", initial=base.folder.parent
    )
    torch.testing.assert_close(base.model.state_dict(), other.model.state_dict())
    assert not other.model.context[0].weight.requires_grad
    assert other.model.refine.delta[-1].weight.requires_grad
    assert other.update(0)["lr"] == pytest.approx(6e-5)
    assert base.model.refine.delta[-1].weight.count_nonzero() == 0
    assert other.model.refine.delta[-1].weight.count_nonzero() > 0


def test_released_checkpoints_match_training_and_keep_the_frozen_policy():
    root = Path(__file__).resolve().parents[1]
    reports = json.loads((root / "experiments/five_hour/training.json").read_text())["models"]
    assert set(reports) == {"ironclad", *SEARCH_CHARACTERS}
    for char, meta in reports.items():
        path = root / meta["checkpoint"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
        if char == "ironclad":
            with np.load(path, allow_pickle=False) as weights:
                assert weights["left"].shape[-1] == meta["rank"]
            continue
        model = Student.load(path, char)
        original = Student.load(path.parent / "individual.npz", char)
        assert model.refine is not None
        assert model.forecast.scale == original.forecast.scale
        for name, w in original.state_dict().items():
            if not name.startswith("forecast.") or meta["forecast"] == "original":
                torch.testing.assert_close(model.state_dict()[name], w, rtol=0, atol=0)
        game = Runs(4, 80385, character=char)
        x = model.encoder(game.schema)(game.observe())
        with torch.no_grad():
            logits, value = model(x)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
        assert (x.engine_actions(logits.argmax(1)) >= 0).all()
