"""Sources for the two disjoint Watcher Heart replay panels."""

from pathlib import Path

import numpy as np
from sts_env import replay_games

from scripts import check_supplies as supplies
from scripts.check_routes import BOSS, DECK, HERO
from scripts.seed_audit import read_rows
from scripts.train_city import fold_of
from stsbot.a20.environment import config_for

SOURCE = Path("experiments/watcher-lines/entrances.jsonl.gz")
# All four archives used the same policy on floors 55 and 56.
SOURCES = {
    "v1.13": (BOSS / "rows.jsonl.gz", 1, 102),
    "v1.12": (DECK / "rows.jsonl.gz", 1, 101),
    "v1.10": (supplies.ROOT / "rows.jsonl.gz", 0, 75),
    "history": (supplies.ROOT / "history.jsonl.gz", 0, 120),
}


def primary():
    """Archived test fold of the double-boss study, now used for development."""
    seen = set()
    previous = -1
    early = 0
    for row in read_rows(SOURCE):
        seed, index = int(row["seed"]), row["index"]
        if seed in seen or fold_of(seed) != "test" or not previous < index < 5120:
            raise ValueError("Invalid primary entrance")
        previous = index
        seen.add(seed)
        early += index < 1024
        yield row
    if (early, len(seen)) != (116, 630):
        raise ValueError("Incomplete primary archive")


def archived():
    for label, (file, side, count) in SOURCES.items():
        total = 0
        for row in read_rows(file):
            if row["floors"][side] >= 55:
                total += 1
                yield label, int(row["seed"]), row["actions"][side] or row["actions"][0]
        if total != count:
            raise ValueError(f"Missing entrances in {label}")


def trace(schema, seed, actions, *, character=HERO):
    moves = np.asarray(actions, dtype=np.int32)
    out = schema.alloc_rows(len(moves), tables=["mask", "scalars"])
    if not len(moves) or moves.min() < 0 or moves.max() >= out["mask"].shape[1]:
        raise ValueError("Invalid action index")
    result = replay_games(
        config_for(character), [seed], moves, [0, len(moves)], None, out, num_threads=1
    )
    outcome = schema.enums["outcome"][result["outcome"][0]]
    if (
        result["status"][0]
        or result["t"][0] != len(moves)
        or not result["terminated"][0]
        or result["truncated"][0]
        or not out["mask"][np.arange(len(moves)), moves].all()
        or outcome not in ("VICTORY", "DEATH", "STALLED", "TURN_CAP", "DECISION_CAP")
    ):
        raise ValueError(f"Invalid replay for {seed}")
    state = out["scalars"]
    floor = state[:, schema.col("scalars", "floor")]
    if not (floor == 55).any():
        raise ValueError("Missing Act IV elite")
    at = np.flatnonzero(floor == 56)
    if not len(at):
        if outcome == "VICTORY":
            raise ValueError("Victory without a Heart entrance")
        return None
    start = int(at[0])
    return start, int(state[start, schema.col("scalars", "hp")]), outcome == "VICTORY"
