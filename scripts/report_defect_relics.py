"""Verify the first changed relic on each paired A20 run and replay its continuation."""

import json
from collections import Counter

import numpy as np
from sts_env import eval_seed, replay_games
from sts_env.replay import OK

from scripts.ascension_replay import replay
from scripts.defect_city import read
from scripts.defect_endgame import SOURCE
from stsbot.a20.defect_deck import DeckBuilder
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import RELICS
from stsbot.a20.tactics import SOURCE as SLOT

COHORTS = ("dev20", "after20", "confirm-after20", "heldout-after20")


def changes(batch, builder):
    """Find the first deviation using only information visible at each relic screen."""
    schema = builder.schema
    offsets = np.cumsum([0, *[len(r["actions"]) for r in batch]])
    actions = [a for r in batch for a in r["actions"]]
    obs = schema.alloc_rows(len(actions), ("scalars", "mask", "options", "cards", "relics"))
    seeds = [int(eval_seed(r["seed"], r["index"])) for r in batch]
    if seeds != [r["game_seed"] for r in batch]:
        raise ValueError("Incorrect evaluation seed")
    info = replay_games(config_for("defect"), seeds, actions, offsets, None, obs, num_threads=2)
    if (
        (info["status"] != OK).any()
        or not info["terminated"].all()
        or info["truncated"].any()
        or not np.array_equal(info["t"], np.diff(offsets))
        or not obs["mask"][np.arange(len(actions)), actions].all()
    ):
        raise ValueError("Invalid reference replay")
    offer = obs["scalars"][:, builder.s["decision_kind"]] == builder.boss_relic
    for i, r in enumerate(batch):
        for k in np.flatnonzero(offer[offsets[i] : offsets[i + 1]]):
            j = offsets[i] + k
            a = builder.relic(obs, j, actions[j])
            if a != actions[j]:
                name = RELICS[obs["options"][j, SLOT[a], 1]]
                yield r, int(k), int(a), name
                break


def compare(before, after):
    builder = DeckBuilder(Runs(1, 0, character="defect").schema)
    replacements = {r["game_seed"]: r for r in after}
    if len(replacements) != len(after) or len({r["game_seed"] for r in before}) != len(before):
        raise ValueError("Repeated seed")
    by_relic = Counter()
    for start in range(0, len(before), 16):
        for row, step, action, name in changes(before[start : start + 16], builder):
            changed = replacements.get(row["game_seed"])
            if (
                not changed
                or changed["relic_step"] != step
                or changed["relic"] != name
                or changed["actions"][: step + 1] != row["actions"][:step] + [action]
            ):
                raise ValueError("Missing or incorrect first changed relic")
            replay(changed)
            by_relic[name] += 1
    if by_relic.total() != len(after):
        raise ValueError("Unexpected replacement")
    pairs = [(r, replacements.get(r["game_seed"], r)) for r in before]
    results = {"games": len(before), "changed": by_relic}
    for floor in (17, 33, 34, 45, 50, 51, 55, 56, 57):

        def reached(row, floor=floor):
            return bool(row["heart_killed"]) if floor == 57 else row["floor"] >= floor

        results[str(floor)] = {
            "before": sum(reached(a) for a, b in pairs),
            "after": sum(reached(b) for a, b in pairs),
            "gain": sum(not reached(a) and reached(b) for a, b in pairs),
            "loss": sum(reached(a) and not reached(b) for a, b in pairs),
        }
    return results


if __name__ == "__main__":
    base = [r for name in COHORTS for r in read(SOURCE / (name + ".jsonl.gz"))]
    print(json.dumps(compare(base, read(SOURCE / "relic-changes.jsonl.gz")), indent=2))
