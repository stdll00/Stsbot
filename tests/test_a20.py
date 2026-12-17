"""Offline tests. Use a tiny deterministic policy in place of a teacher download."""

import numpy as np
import pytest
import torch
from sts_env import eval_seeds, train_seed

from stsbot.a20 import teacher
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import choose, play, summarize
from stsbot.a20.imitate import dataset, imitate
from stsbot.a20.student import Choices, Encoder, Student
from stsbot.a20.tune import reward, tune


class FirstLegal:
    @staticmethod
    def logits(obs, mask):
        return np.where(mask, 0, -1e9).astype(np.float32)


@pytest.fixture
def demos(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "net", FirstLegal(), raising=False)
    monkeypatch.setattr(teacher, "greedy", np.argmax, raising=False)
    paths = [tmp_path / f"{i:06d}.npz" for i in range(3)]
    for i, path in enumerate(paths):
        task = train_seed(731, 0, i), path, "ironclad"
        steps, hearts = teacher._collect(task)
        assert steps > 1 and not hearts
        assert teacher._collect(task) == (steps, hearts)
    return paths


def test_teacher_cache_checks_hash_before_execution(tmp_path):
    (tmp_path / "LICENSE").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        teacher.prepare(tmp_path)


def test_distillation_only_targets_legal_actions_and_rejects_bad_replays(demos):
    data = dataset(demos, set())
    torch.testing.assert_close(data.targets.sum(1), torch.ones(len(data.chosen)))
    assert (data.targets[data.x.actions < 0] == 0).all()
    assert (data.chosen == 0).all()
    assert (data.targets.argmax(1) == data.chosen).all()
    assert ((data.targets > 0).sum(1) > 1).any()
    with pytest.raises(ValueError, match="Duplicate seed"):
        dataset([demos[0], demos[0]], set())
    with np.load(demos[1]) as demo:
        bad = dict(demo)
    bad["logits"][0, :] = 0
    np.savez(demos[1], **bad)
    with pytest.raises(ValueError, match="replay mismatch"):
        dataset([demos[1]], set())
    bad["seed"] = eval_seeds(731, 1)[0]
    np.savez(demos[1], **bad)
    with pytest.raises(ValueError, match="evaluation seed"):
        dataset([demos[1]], set())


def test_student_masks_padding_and_scores_each_choice_independently_of_position(demos):
    x = dataset(demos[:1], set()).x
    model = Student(x.state.size(1), x.moves.size(2))
    logits, value = model(x)
    assert (x.actions < 0).any()
    assert (logits.softmax(1)[x.actions < 0] == 0).all()
    shuffled = Choices(x.state, x.moves.flip(1), x.ids.flip(1), x.actions.flip(1))
    other, other_value = model(shuffled)
    torch.testing.assert_close(other.flip(1), logits)
    torch.testing.assert_close(other_value, value)


def test_full_run_pipeline_and_seed_isolation(demos, tmp_path):
    bc = tmp_path / "bc.npz"
    ppo = tmp_path / "ppo.npz"
    imitation = imitate(tmp_path, bc, episodes=3, holdout=1, epochs=2, seed=9)
    student = tune(bc, ppo, seed=12, updates=1, envs=4, horizon=16)
    assert not torch.equal(imitation.policy[-1].weight, student.policy[-1].weight)
    model = Student.load(ppo)
    records = play(model, 42, 5, 10, True)
    assert len(records) == 5
    assert [r["game_seed"] for r in records] == eval_seeds(42, 5, start=10).tolist()
    assert all(
        r["ascension"] == 20 and r["start_floor"] == 0 and not r["illegal_actions"] for r in records
    )
    assert play(model, 42, 1, 12, True) == records[2:3]


def test_heart_is_distinct_from_victory_and_hp_is_measured_before_reset():
    games = Runs(4, 27)
    schema = games.schema
    step = {k: np.zeros_like(games.ring[k][0]) for k in ("events", "terminated", "ep_stats")}
    step["events"][:, schema.col("events", "hp_lost")] = [8, 8, 0, 0]
    step["events"][:, schema.col("events", "hp_healed")] = [4, 0, 0, 0]
    step["events"][:, schema.col("events", "floor_delta")] = [1, 1, 0, 0]
    step["events"][:, schema.col("events", "victory")] = [0, 0, 1, 1]
    step["terminated"][:] = [0, 1, 1, 1]
    step["ep_stats"][:, schema.col("ep_stats", "heart_killed")] = [1, 0, 0, 1]
    torch.testing.assert_close(reward(step, schema), torch.tensor([0.0, -1.05, -1.0, 5.0]))
    rows = [
        {"heart_killed": heart, "act": act, "outcome": outcome, "floor": floor}
        for heart, act, outcome, floor in [
            (0, 3, "VICTORY", 51),
            (1, 4, "VICTORY", 57),
            (0, 1, "TURN_CAP", 5),
        ]
    ]
    assert "Heart 1/3 (33.3%)" in summarize(rows)


def test_free_kill_override_requires_a_legal_confirmed_win():
    games = Runs(3, 42)
    obs = games.observe()
    obs["mask"][:] = 0
    obs["mask"][:, [0, 1, 2]] = 1
    obs["scalars"][:, games.schema.col("scalars", "free_kill_plays_0")] = [3, 4, 0]
    x = Encoder(games.schema)(obs)
    logits = torch.tensor([[3.0, 1.0, 2.0]]).expand(3, -1)
    assert choose(logits, x, False)[0].tolist() == [0, 0, 0]
    picks, changed = choose(logits, x, True)
    assert x.engine_actions(picks).tolist() == [2, 0, 0]
    assert changed.tolist() == [True, False, False]


def test_two_card_search_leaves_the_live_game_intact_and_finishes_this_turn():
    from stsbot.a20.search import two_card_wins

    n = 32
    games = Runs(n, 42, eval_seeds(42, n))
    encoder = Encoder(games.schema)
    pending = np.zeros(n, dtype=bool)
    combos = 0
    for _ in range(32):
        x = encoder(games.observe())
        assert x.free_kills.any(1).numpy()[pending].all()
        openers = two_card_wins(games, x, np.ones(n, dtype=bool))
        assert games.env.pool_live == 0
        # Prefer the first legal card to ending the turn.
        logits = ((x.actions > 0) & (x.actions < 71)).float()
        picks, _ = choose(logits, x, True, openers)
        step = games.step(x.engine_actions(picks))
        won = step["events"][:, games.schema.col("events", "combat_won")]
        assert won[pending].all()
        pending = openers.any(1).numpy()
        combos += pending.sum()
        if combos > 0 and not pending.any():
            break
    assert combos > 0
