"""Fixed-seed comparisons. Score each requested fight once, including losses."""

from dataclasses import dataclass

import numpy as np
import sts_env
import torch

from .combat import ACTIONS, BASH, DEFEND, ENCOUNTERS, END, STRIKE, Combat, State
from .ppo import Policy


@dataclass(frozen=True)
class Result:
    index: int
    encounter: str
    won: bool
    hp: int
    decisions: int


def rules(state: State) -> np.ndarray:
    """Take an immediate kill, otherwise block large hits, apply vulnerable, attack."""
    legal = state.legal
    target = state.enemy_hp + state.enemy_block
    return np.select(
        [
            legal[:, STRIKE] & (target <= state.damage[:, STRIKE]),
            legal[:, BASH] & (target <= state.damage[:, BASH]),
            legal[:, DEFEND] & (state.incoming - state.block >= 5),
            legal[:, BASH] & (state.vulnerable == 0),
            legal[:, STRIKE],
            legal[:, BASH],
        ],
        [STRIKE, BASH, DEFEND, BASH, STRIKE, BASH],
        default=END,
    )


def random_actions(state: State, generators) -> np.ndarray:
    # Uniform over legal card slots (including duplicates) and end turn.
    cumulative = state.copies.cumsum(axis=1)
    draws = np.array([g.integers(n) for g, n in zip(generators, cumulative[:, -1], strict=True)])
    return (draws[:, None] >= cumulative).sum(axis=1)


def _trace(state: State, action: int):
    print(
        f"turn={state.turn[0]} hp={state.hp[0]} block={state.block[0]} "
        f"energy={state.energy[0]} enemy_hp={state.enemy_hp[0]} "
        f"enemy_block={state.enemy_block[0]} incoming={state.incoming[0]} "
        f"vulnerable={state.vulnerable[0]} hand={state.hand[0].tolist()} -> {ACTIONS[action]}"
    )


@torch.inference_mode()
def evaluate(
    policy: Policy | str, episodes: int, seed: int, start: int = 0, *, trace: bool = False
) -> list[Result]:
    """Use the engine's reserved evaluation seed space (high bit set)."""
    results = []
    for offset in range(start, start + episodes, 128):
        size = min(128, start + episodes - offset)
        seeds = sts_env.eval_seeds(seed, size, start=offset)
        env = Combat(size, seed, episode_seeds=seeds)
        encounters = np.where(env.state.jaw_worm, ENCOUNTERS[1], ENCOUNTERS[0])
        if policy == "random":
            generators = [np.random.default_rng([seed, offset + i]) for i in range(size)]
        # A faster fight may autoreset many times while waiting for the slowest slot.
        pending = np.ones(size, dtype=bool)
        decisions = 0
        while pending.any():
            state = env.state
            if policy == "random":
                actions = random_actions(state, generators)
            elif policy == "rules":
                actions = rules(state)
            else:
                x = torch.from_numpy(state.features())
                dist = policy.distribution(x, torch.from_numpy(state.legal))
                actions = dist.logits.argmax(dim=1).numpy()
            if trace:
                _trace(state, actions[0])
            step = env.step(actions)
            decisions += 1
            for i in np.flatnonzero(step.done & pending):
                results.append(
                    Result(
                        offset + int(i),
                        str(encounters[i]),
                        bool(step.won[i]),
                        int(step.final_hp[i]),
                        decisions,
                    )
                )
            pending &= ~step.done
    return sorted(results, key=lambda r: r.index)
