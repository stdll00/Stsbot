"""Replay the Silent two-offer search, including its failed alternatives."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import replay_games

from scripts.silent_forecast import CONFIG
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import actions_for, decision, eligible, train_parent
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.tactics import VERB

# Free-kill words are a combat aid. No reward feature reads them, and
# recomputing them during replay does not change the engine trajectory.
REPLAY = dict(CONFIG, sts=dict(CONFIG["sts"], free_kill=False))
CARD_MOVE = np.isin(VERB, ("SELECT_CARD", "SKIP"))


class Replay:
    def __init__(self):
        self.schema = Runs(1, 2026, character="silent").schema
        self.view = RewardView(self.schema)
        self.counts = Counter()

    def play(self, seed, actions, expected, *, offers=True):
        """Verify the full trajectory. Materialize just the relevant public observations."""
        moves = np.asarray(actions, dtype=np.int32)
        if (
            not 0 < len(moves) <= CONFIG["decision_cap"]
            or ((moves < 0) | (moves >= len(VERB))).any()
        ):
            raise ValueError("Invalid action list")
        want = CARD_MOVE[moves] if offers else np.zeros(len(moves), bool)
        want[-1] = True
        steps = np.flatnonzero(want)
        tables = ("scalars", "mask", "cards", "relics") if offers else ("scalars", "mask")
        obs = self.schema.alloc_rows(len(steps), tables=tables)
        result = replay_games(REPLAY, [int(seed)], moves, [0, len(moves)], want, obs, num_threads=1)
        if (
            result["status"][0]
            or result["truncated"][0]
            or not result["terminated"][0]
            or result["t"][0] != len(moves)
        ):
            raise ValueError(f"Illegal or incomplete trajectory at step {result['t'][0]}")
        outcome = self.schema.enums["outcome"][result["outcome"][0]]
        state = obs["scalars"][-1]
        s = self.view.s
        victory = outcome == "VICTORY"
        floor = int(state[s["floor"]]) + int(victory)
        act = int(state[s["act"]])
        won = int(victory and act == 4)
        keys = sum(int(state[s[c + "_key"]]) for c in ("ruby", "emerald", "sapphire"))
        if (
            expected["outcome"] != outcome
            or expected["floor"] != floor
            or expected["act"] != act
            or expected["keys"] != keys
            or expected["heart_killed"] != won
            or (victory and not won and (act != 3 or floor != 52 or keys == 3))
            or (won and (keys != 3 or floor != 57 or expected["last_encounter"] != "The Heart"))
        ):
            raise ValueError(f"Terminal mismatch for {seed} at floor {floor}")
        self.counts.update(trajectories=1, actions=len(actions), kills=won)
        public = []
        if offers:
            for i, t in enumerate(steps.tolist()):
                offer = decision(self.view.describe(obs, i), t, actions[t])
                if offer:
                    public.append(offer)
        return public

    def search(self, row):
        seed = row["game_seed"]
        roots = row["branches"]
        actual = self.play(seed, row["actions"], row)
        if [v for v in actual if eligible(row, v)] != [root["first"] for root in roots]:
            raise ValueError("Missing or altered parent offer")
        for root in roots:
            first = root["first"]
            actions = actions_for(row, root, "single")
            if actions[first["step"]] != first["other"]:
                raise ValueError("Wrong first intervention")
            public = self.play(seed, actions, root["single"])
            second = next((v for v in public if v["step"] > first["step"]), None)
            if second != root.get("second") or ("double" in root) != (second is not None):
                raise ValueError("Expected exactly the next offer on the changed path")
            if second:
                actions = actions_for(row, root, "double")
                if actions[second["step"]] != second["other"]:
                    raise ValueError("Wrong second intervention")
                self.play(seed, actions, root["double"], offers=False)
        self.counts.update(parents=1, offers=len(roots))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+", help="Completed search shards or examples")
    p.add_argument("--train-start", type=int, help="Require a consecutive, training-only series")
    args = p.parse_args()
    replay = Replay()
    for path in args.paths:
        for row in read(path):
            if args.train_start is not None:
                train_parent(row, args.train_start + replay.counts["parents"])
            replay.search(row)
        print(path.name, dict(replay.counts), flush=True)
    if not replay.counts["parents"]:
        raise ValueError("Empty search")


if __name__ == "__main__":
    main()
