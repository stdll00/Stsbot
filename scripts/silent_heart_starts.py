"""Every Silent A20H Heart entry from the three archived combined-policy panels."""

import gzip
import json
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.ascension_replay import HEART
from stsbot.a20.environment import Runs, config_for

ROOT = Path(__file__).resolve().parents[1]
# Panel seed, number of archived double-boss entrants, number reaching the Heart.
PANELS = {
    "evaluation": (918460, 661, 17),
    "validation": (918477, 701, 18),
    "fresh": (918492, 657, 23),
}


def heart_start(row, source, cohort, *, schema=None):
    """Replay a complete Neow run. Locate the first Heart observation, including setup."""
    if schema is None:
        schema = Runs(1, 2026, character="silent").schema
    actions = row["actions"]
    n = len(actions)
    config = config_for("silent")
    seed = int(eval_seed(row["seed"], row["index"]))
    if (
        row.get("character", "silent") != "silent"
        or row.get("split", "eval") != "eval"
        or row["ascension"] != 20
        or row["start_floor"] != 0
        or str(seed) != str(row["game_seed"])
        or row["illegal_actions"]
        or not 0 < n <= config["decision_cap"]
        or row["decisions"] != n
        or any(type(a) is not int or not 0 <= a < schema["mask"].shape[0] for a in actions)
    ):
        raise ValueError(f"Expected a Silent A20H Neow run in {source} at {row['index']}")

    obs = schema.alloc_rows(n, ("scalars", "monsters", "mask", "potions"))
    result = replay_games(config, [seed], actions, [0, n], None, obs, num_threads=1)
    if (
        result["status"][0]
        or result["t"][0] != n
        or not result["terminated"][0]
        or result["truncated"][0]
        or not obs["mask"][np.arange(n), actions].all()
        or schema.enums["outcome"][result["outcome"][0]] != row["outcome"]
        or row["heart_killed"] != int(row["outcome"] == "VICTORY")
    ):
        raise ValueError(f"Invalid Heart replay in {source} at {row['index']}")
    monsters = obs["monsters"][:, :, schema.col("monsters", "monster_id")]
    encounters = np.flatnonzero((monsters == HEART).any(axis=1))
    if not len(encounters):
        raise ValueError(f"No Heart encounter in {source} at {row['index']}")
    step = int(encounters[0])
    pots = obs["potions"][step, :, schema.col("potions", "potion_id")]
    return dict(
        row,
        character="silent",
        game_seed=str(seed),
        start=step,
        source=source,
        cohort=cohort,
        heart_start_hp=int(obs["scalars"][step, schema.col("scalars", "hp")]),
        heart_start_potions=int((pots > 0).sum()),
    )


def starts(cohorts=tuple(PANELS)):
    """Use one policy throughout. Exclude wins-only archives and alternative boss lines."""
    schema = Runs(1, 2026, character="silent").schema
    seen = set()
    for cohort in cohorts:
        seed, bosses, hearts = PANELS[cohort]
        source = f"experiments/silent-double/{cohort}/combined.jsonl.gz"
        count = 0
        entrants = []
        with gzip.open(ROOT / source, "rt", encoding="utf8") as f:
            for row in map(json.loads, f):
                if (
                    row["seed"] != seed
                    or row["variant"] != "combined"
                    or row["swap"]
                    or row["trials"] != 4
                    or row["game_seed"] in seen
                ):
                    raise ValueError(f"Unexpected or duplicate run in {source} at {row['index']}")
                seen.add(row["game_seed"])
                count += 1
                if row["floor"] >= 56:
                    entrants.append(row)
        if (count, len(entrants)) != (bosses, hearts):
            raise ValueError(f"Incomplete Heart cohort in {source}")
        for row in entrants:
            yield heart_start(row, source, cohort, schema=schema)


def extra_starts():
    """Additional historical Heart starts, separate from the combined and deck panels."""
    schema = Runs(1, 2026, character="silent").schema
    # Reserve each whole panel, including games that never reached the Heart.
    seen = {
        int(eval_seed(seed, i))
        for seed, count in [
            *((seed, 32768) for seed, _, _ in PANELS.values()),
            (943273, 4096),
            (965803, 16384),
            (965807, 32768),
        ]
        for i in range(count)
    }
    entries = []

    def add(row, source):
        seed = int(row["game_seed"])
        if seed in seen:
            raise ValueError(f"Repeated Heart seed in {source}")
        seen.add(seed)
        entries.append(heart_start(row, source, "extra", schema=schema))

    # The original v1.7 arm is always first. Include every Silent entry, without
    # looking at how any alternative Heart line performed.
    source = "experiments/browser-v1.8/prior.jsonl.gz"
    with gzip.open(ROOT / source, "rt", encoding="utf8") as f:
        for old in map(json.loads, f):
            if old["hero"] != "silent":
                continue
            actions = old["actions"][0]
            row = {
                "seed": 853971203,
                "index": old["index"],
                "game_seed": str(old["seed"]),
                "ascension": 20,
                "start_floor": 0,
                "actions": actions,
                "decisions": len(actions),
                "floor": old["floors"][0],
                "illegal_actions": 0,
                "heart_killed": int(old["hearts"][0]),
                "outcome": "VICTORY" if old["hearts"][0] else "DEATH",
            }
            add(row, source)
    if len(entries) != 37:
        raise ValueError("Incomplete historical Silent Heart archive")
    for arm in ("base", "tactics"):
        source = f"experiments/silent-strategy/tactics/{arm}.jsonl.gz"
        with gzip.open(ROOT / source, "rt", encoding="utf8") as f:
            for i, row in zip(range(512), map(json.loads, f), strict=True):
                if (row["seed"], row["index"]) != (932841, i):
                    raise ValueError(f"Unexpected tactics archive in {source}")
                if row["floor"] >= 56:
                    add(row, source)
    if len(entries) != 39:
        raise ValueError("Incomplete additional Heart archive")
    yield from entries
