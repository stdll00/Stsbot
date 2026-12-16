from dataclasses import replace

import numpy as np
import pytest
import torch

from stsbot.combat import BASH, DEFEND, END, STRIKE, Combat
from stsbot.evaluate import evaluate, rules, take_lethal
from stsbot.ppo import Policy


def test_lethal_accounts_for_energy_copies_block_and_vulnerable():
    # Strike deals 6 (9 against Vulnerable), Bash deals 8 (12) and applies Vulnerable.
    state = replace(
        Combat(8, 0).state,
        energy=np.array([1, 2, 2, 3, 3, 3, 3, 3]),
        enemy_hp=np.array([6, 8, 13, 12, 17, 17, 21, 22]),
        enemy_block=np.array([0, 0, 0, 0, 0, 1, 0, 0]),
        vulnerable=np.array([0, 0, 0, 0, 0, 0, 1, 1]),
        copies=np.array(
            [
                [1, 1, 1, 0],  # One Strike.
                [1, 1, 1, 1],  # One Bash.
                [1, 3, 1, 1],  # Not enough energy for the third Strike or Bash + Strike.
                [1, 1, 1, 0],  # Only one Strike in hand.
                [1, 1, 1, 1],  # Bash + Strike wins exactly.
                [1, 1, 1, 1],  # Enemy block prevents lethal.
                [1, 1, 1, 1],  # Already Vulnerable.
                [1, 1, 1, 1],  # Cannot apply the damage multiplier twice.
            ]
        ),
        damage=np.array([[0, 6, 0, 0]] + [[0, 6, 0, 8]] * 5 + [[0, 9, 0, 12]] * 2),
    )
    proposed = np.full(8, DEFEND)
    proposed[5] = STRIKE
    np.testing.assert_array_equal(
        take_lethal(state, proposed),
        [STRIKE, BASH, DEFEND, DEFEND, BASH, STRIKE, BASH, DEFEND],
    )


def test_planned_kills_finish_before_the_enemy_turn():
    env = Combat(64, 42)
    active = np.zeros(64, dtype=bool)
    finishes = 0
    multi_card = 0
    for _ in range(48):
        state = env.state
        lethal = take_lethal(state, np.full(64, END))
        # Once a combo starts, the rest of it must still be playable.
        assert (lethal[active] != END).all()
        active = lethal != END
        step = env.step(np.where(active, lethal, rules(state)))
        assert step.won[active & step.done].all()
        finishes += (active & step.won).sum()
        active &= ~step.done
        multi_card += active.sum()
        np.testing.assert_array_equal(state.turn[active], env.state.turn[active])
    assert finishes > 0 and multi_card > 0


def test_hybrid_keeps_paired_results_and_never_loses_hp_to_the_override():
    model = Policy(Combat(1, 0).state.features().shape[1])
    # Prefer Strike, then End, so the policy can miss a winning Bash.
    with torch.no_grad():
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.copy_(torch.tensor([2, 3, 1, 0]))
    plain = evaluate(model, 64, 23)
    hybrid = evaluate(model, 64, 23, hybrid=True)
    assert any(b.hp > a.hp for a, b in zip(plain, hybrid, strict=True))
    for a, b in zip(plain, hybrid, strict=True):
        assert (a.index, a.encounter) == (b.index, b.encounter)
        assert b.hp >= a.hp
    with pytest.raises(ValueError, match="trained policy"):
        evaluate("random", 1, 23, hybrid=True)
