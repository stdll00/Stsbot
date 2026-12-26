"""Replay ascension records without loading a policy. Report one summary per file."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_episodes, replay_games, vocab_names

from stsbot.a20.environment import Runs, config_for

LIVE = Path("experiments/ascension/live")
HEART = vocab_names()["monster"].index("CorruptHeart") + 1


def replay(row):
    """Validate one complete Neow run and return independently reconstructed milestones."""
    hero, level = row["character"], row["ascension"]
    seed, index = row["seed"], row["index"]
    config = config_for(hero, ascension=level)
    game_seed = int(eval_seed(seed, index))
    if str(row["game_seed"]) != str(game_seed):
        raise ValueError(f"Wrong game_seed at index {index}")
    game = Runs(1, seed, [game_seed], hero, ascension=level)
    schema = game.schema
    actions = row["actions"]
    n = len(actions)
    if not 0 < n <= config["decision_cap"] or any(
        type(a) is not int or not 0 <= a < schema["mask"].shape[0] for a in actions
    ):
        raise ValueError(f"Invalid actions at index {index}")
    obs = schema.alloc_rows(n, ("scalars", "mask", "monsters", "potions"))
    args = config, [game_seed], actions, [0, n]
    result = replay_games(*args, None, obs, num_threads=1)
    if (
        result["status"][0]
        or result["t"][0] != n
        or not result["terminated"][0]
        or result["truncated"][0]
        or not obs["mask"][np.arange(n), actions].all()
        or not (obs["scalars"][:, schema.col("scalars", "ascension")] == level).all()
    ):
        raise ValueError(f"Invalid replay at index {index}, decision {result['t'][0]}")

    # replay_games writes pre-action observations only. Play the final action in
    # a restored environment to get exact ep_stats, even for deaths and caps.
    episodes, _ = replay_episodes(*args, [n - 1], num_threads=1)
    game.env.load_episode(0, episodes[0])
    if not game.step([actions[-1]])["terminated"][0]:
        raise ValueError(f"Unfinished game at index {index}")
    actual = game.result(0)
    if actual["outcome"] != schema.enums["outcome"][result["outcome"][0]]:
        raise ValueError(f"Inconsistent terminal outcome at index {index}")

    # The Heart is one floor earlier below A20. Identify it by enemy type.
    monsters = obs["monsters"][:, :, schema.col("monsters", "monster_id")]
    encounters = np.flatnonzero((monsters == HEART).any(axis=1))
    actual.update(heart_start_hp=None, heart_start_potions=None)
    if len(encounters):
        t = encounters[0]
        actual["heart_start_hp"] = int(obs["scalars"][t, schema.col("scalars", "hp")])
        potions = obs["potions"][t, :, schema.col("potions", "potion_id")]
        actual["heart_start_potions"] = int((potions > 0).sum())
    optional = {"start_floor", "decisions", "hp", "heart_start_hp", "heart_start_potions"}
    for key, value in actual.items():
        if key in optional and key not in row:
            continue
        if key not in row or row[key] != value:
            raise ValueError(f"Mismatch at index {index} for {key}, expected {value}")
    act4 = actual["act"] == 4
    victory = actual["outcome"] == "VICTORY"
    return {
        "act3_clear": int(act4 or (actual["act"] == 3 and victory)),
        "act4": int(act4),
        "heart_reached": int(bool(len(encounters))),
        "heart_killed": actual["heart_killed"],
    }


def verify(path):
    totals = Counter()
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            cohort = row["character"], row["ascension"], row["seed"], row.get("version")
            if i == 0:
                expected, start = cohort, row["index"]
            if cohort != expected or row["index"] != start + i:
                raise ValueError(f"Mixed or non-contiguous records in {path} at line {i + 1}")
            totals.update(replay(row))
            totals["runs"] += 1
    if not totals:
        raise ValueError(f"Empty file {path}")
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    paths = parser.parse_args().paths or sorted(LIVE.glob("*.jsonl.gz"))
    if not paths:
        parser.error(f"No records in {LIVE}")
    for path in paths:
        print(json.dumps({"file": path.as_posix(), **verify(path)}), flush=True)


if __name__ == "__main__":
    main()
