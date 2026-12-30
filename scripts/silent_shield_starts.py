"""Recover paired A20H Silent entries before the first Shield and Spear decision."""

import gzip
import json

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.ascension_replay import HEART
from scripts.silent_heart_starts import PANELS, ROOT
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_shield import SHIELD, SPEAR

# Source, evaluation seed, archive size, Shield and Spear entries, Heart entries.
COHORTS = {
    "dev": ("silent-heart/fresh", 965803, 16384, 24, 9),
    "final": ("silent-heart/final", 965807, 32768, 60, 18),
    **{
        name: (f"silent-double/{name}/combined", seed, bosses, count, hearts)
        for (name, (seed, bosses, hearts)), count in zip(PANELS.items(), (50, 48, 61), strict=True)
    },
    "deck": ("silent-deck/deck", 943273, 4096, 9, 4),
}


def shield_start(row, source, cohort, *, schema=None):
    """Use native replay to identify both combat boundaries and check the original game."""
    if schema is None:
        schema = Runs(1, 2026, character="silent").schema
    actions = row["actions"]
    n = len(actions)
    seed = int(eval_seed(row["seed"], row["index"]))
    config = config_for("silent")
    if (
        row.get("character", "silent") != "silent"
        or row.get("split", "eval") != "eval"
        or row["ascension"] != 20
        or row["start_floor"] != 0
        or row["act"] != 4
        or str(seed) != str(row["game_seed"])
        or row["illegal_actions"]
        or not 0 < n <= config["decision_cap"]
        or row["decisions"] != n
        or any(type(a) is not int or not 0 <= a < schema["mask"].shape[0] for a in actions)
    ):
        raise ValueError(f"Invalid A20H Silent record in {source} at {row['index']}")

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
        raise ValueError(f"Invalid replay in {source} at {row['index']}")

    ids = obs["monsters"][:, :, schema.col("monsters", "monster_id")]
    shield, spear = (ids == SHIELD).any(1), (ids == SPEAR).any(1)
    fight = np.flatnonzero(shield | spear)
    hearts = np.flatnonzero((ids == HEART).any(1))
    if not len(fight) or not (shield[fight[0]] and spear[fight[0]]):
        raise ValueError(f"Missing Shield and Spear in {source} at {row['index']}")
    start = int(fight[0])
    heart = int(hearts[0]) if len(hearts) else None
    if (heart is not None) != (row["floor"] >= 56) or (heart is not None and heart <= fight[-1]):
        raise ValueError(f"Inconsistent Heart entry in {source} at {row['index']}")
    hp = obs["scalars"][:, schema.col("scalars", "hp")]
    turns = obs["scalars"][fight, schema.col("scalars", "turn")]
    first = fight[np.r_[True, np.diff(turns) > 0]]
    pots = obs["potions"][:, :, schema.col("potions", "potion_id")]
    return dict(
        row,
        character="silent",
        game_seed=str(seed),
        source=source,
        cohort=cohort,
        start=start,
        shield_hp=int(hp[start]),
        shield_potions=int((pots[start] > 0).sum()),
        shield_turns=int(turns.max()),
        shield_turn_hp=hp[first].tolist(),
        heart_step=heart,
        heart_start_hp=int(hp[heart]) if heart is not None else None,
        heart_start_potions=int((pots[heart] > 0).sum()) if heart is not None else None,
    )


def starts(cohorts=None):
    """Yield all qualifying runs, retaining wins and losses in original archive order."""
    schema = Runs(1, 2026, character="silent").schema
    seen = set()
    if isinstance(cohorts, str):
        cohorts = (cohorts,)
    for name in COHORTS if cohorts is None else cohorts:
        path, seed, size, total, hearts = COHORTS[name]
        source = f"experiments/{path}.jsonl.gz"
        entries = []
        with gzip.open(ROOT / source, "rt", encoding="utf8") as f:
            for i, row in zip(range(size), map(json.loads, f), strict=True):
                if (
                    row["seed"] != seed
                    or row["game_seed"] in seen
                    or row.get("swap", False)
                    or row["variant"] != ("combined" if name in PANELS else "deck")
                    or (name in PANELS and row["trials"] != 4)
                    or (name not in PANELS and row["index"] != i)
                ):
                    raise ValueError(f"Unexpected record in {source} at {row['index']}")
                seen.add(row["game_seed"])
                if row["act"] == 4:
                    entries.append(row)
        if len(entries) != total or sum(r["floor"] >= 56 for r in entries) != hearts:
            raise ValueError(f"Incomplete Shield and Spear archive in {source}")
        for row in entries:
            yield shield_start(row, source, name, schema=schema)
