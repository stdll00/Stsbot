"""One environment definition for teacher, replays, training and evaluation."""

import numpy as np
from sts_env import VecEnv

from .characters import DEFAULT, PROFILES

CONFIG = {
    "illegal": "raise",
    "decision_cap": 3000,
    "turn_cap": 30,
    "stall_turns": 20,
    "turn_stall_plays": 15,
    "stall_best": True,
    "revive_turn_cap": 50,
    "caps_lose": True,
    "sts": {
        "character": DEFAULT,
        "episode": "run",
        "neow_fraction": 1.0,
        "neow_ascension": 20,
        "final_act": True,
        "content": "exact",
        "free_kill": True,
        "gold_escrow": True,
        "auto_claim_potions": True,
        "deck_select_no_potions": True,
        "afterstate_nodes": True,
    },
}


def config_for(character, *, ascension=20):
    if type(ascension) is not int or not 0 <= ascension <= 20:
        raise ValueError("Expected an integer ascension from 0 to 20")
    settings = dict(CONFIG["sts"], character=PROFILES[character].name, neow_ascension=ascension)
    return {**CONFIG, "sts": settings}


class Runs:
    """Batched engine with same-step autoreset. Returned rows are valid until slot reuse."""

    def __init__(self, n, seed, seeds=None, character=DEFAULT, *, threads=1, ascension=20):
        self.character = character
        self.ascension = ascension
        config = config_for(character, ascension=ascension)
        self.env = VecEnv(n, num_threads=threads, seed=seed, config=config)
        self.schema = self.env.schema()
        self.ring = self.env.alloc_ring(T=2)
        self.slot = 0
        if seeds is not None:
            for i, game in enumerate(seeds):
                self.env.set_seed_queue(i, [game])
        self.env.reset()
        actual = self.observe()["scalars"][:, self.schema.col("scalars", "character")]
        expected = self.schema.code("player_class", PROFILES[character].player_class)
        if not np.all(actual == expected):
            raise ValueError(f"Unexpected engine character for {character}")
        if not np.all(
            self.observe()["scalars"][:, self.schema.col("scalars", "ascension")] == ascension
        ):
            raise ValueError(f"Unexpected initial ascension for A{ascension}")
        if seeds is not None and not np.array_equal(self.env.episode_seeds(), seeds):
            raise ValueError("The engine did not start the requested seeds")

    def observe(self):
        return {k: self.ring[k][self.slot] for k in self.schema.obs_tables}

    def step(self, actions):
        self.slot ^= 1
        self.env.step(actions, out_slot=self.slot)
        r = {k: v[self.slot] for k, v in self.ring.items()}
        if r["error_code"].any() or r["truncated"].any():
            raise RuntimeError("Truncated or invalid run, check the engine and limits")
        return r

    def result(self, i):
        stats = self.ring["ep_stats"][self.slot, i]
        row = {
            k: int(stats[self.schema.col("ep_stats", k)])
            for k in (
                "ascension",
                "start_floor",
                "act",
                "floor",
                "hp",
                "decisions",
                "heart_killed",
                "illegal_actions",
                "outcome",
            )
        }
        if row["ascension"] != self.ascension or row["start_floor"] != 0 or row["illegal_actions"]:
            raise RuntimeError(f"Invalid A{self.ascension}H episode: {row}")
        row["outcome"] = self.schema.enums["outcome"][row["outcome"]]
        if row["outcome"] in {"ENGINE_ERROR", "UNIMPLEMENTED", "NONE"}:
            raise RuntimeError(f"Invalid A{self.ascension}H outcome: {row}")
        return row
