import numpy as np
import pytest
import sts_env

from stsbot.combat import ACTIONS, END, START_HP, Combat
from stsbot.evaluate import evaluate, rules


def test_legal_actions_match_engine_and_duplicates_are_counted():
    env = Combat(32, 42)
    expected_names = [None, "Strike_R", "Defend_R", "Bash"]
    cards = sts_env.vocab_names()["card"]
    layout = env.env.action_layout()
    for _ in range(24):
        state = env.state
        mask = env.ring["mask"][env.slot]
        raw_cards = env.ring["cards"][env.slot]
        counts = np.zeros_like(state.copies)
        for i, native in zip(*np.nonzero(mask), strict=True):
            if native == sts_env.layout.END_TURN:
                action = END
            else:
                row = layout["src_row"][native]
                card_id = raw_cards[i, row, env.schema.col("cards", "card_id")]
                action = expected_names.index(cards[card_id - 1])
            counts[i, action] += 1
            if counts[i, action] == 1:
                assert native == state.native_ids[i, action]
        np.testing.assert_array_equal(state.copies, counts)
        env.step(rules(state))


def test_illegal_action_rejected_before_stepping():
    env = Combat(1, 42)
    before = env.state
    for invalid in [-1, len(ACTIONS), 0.5, *np.flatnonzero(~before.legal[0])]:
        with pytest.raises(ValueError):
            env.step([invalid])
        assert env.state is before


def test_rewards_use_final_hp_including_healing_and_exclude_reset():
    env = Combat(16, 123)
    gains = np.zeros(16)
    wins = np.zeros(16)
    n_won = n_lost = 0
    for _ in range(64):
        moves = rules(env.state)
        moves[:8] = END  # Force losses alongside winning fights.
        step = env.step(moves)
        gains += step.reward(1)
        wins += step.reward(0)
        done = step.done
        if done.any():
            assert (env.state.hp[done] == START_HP).all()
            assert (step.final_hp[done & ~step.won] == 0).all()
            np.testing.assert_allclose(wins[done], 3 * step.won[done])
            np.testing.assert_allclose(
                gains[done],
                wins[done] + (step.final_hp[done] - START_HP) / START_HP,
                atol=1e-6,
            )
            n_won += step.won.sum()
            n_lost += (done & ~step.won).sum()
            gains[done] = wins[done] = 0
    assert n_won > 0 and n_lost > 0


def test_fixed_eval_seeds_and_first_result_only():
    n = 131  # Cross the evaluation batch boundary.
    seed = 10
    first = 21
    seeds = sts_env.eval_seeds(seed, n, start=first)
    assert (seeds >= 2**63).all()
    assert (Combat(8, seed).env.episode_seeds() < 2**63).all()
    rows = evaluate("random", n, seed, first)
    assert [r.index for r in rows] == list(range(first, first + n))
    assert [r.encounter for r in rows] == [r.encounter for r in evaluate("rules", n, seed, first)]
    assert any(r.won for r in rows) and any(not r.won for r in rows)
    for i in (0, 8, 130):
        assert [rows[i]] == evaluate("random", 1, seed, first + i)
