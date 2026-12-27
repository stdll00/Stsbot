"""Replay paired runs through Act 3 and report decks, key routes and boss outcomes."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.defect_credit import verify
from stsbot.a20.defect_boss import BOSSES
from stsbot.a20.defect_deck import FROST
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import CARDS


def load(path):
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    if not rows:
        raise ValueError("Empty evaluation cohort")
    level, seed = rows[0]["ascension"], rows[0]["seed"]
    if any(
        r["index"] != i
        or r["seed"] != seed
        or r["ascension"] != level
        or r["game_seed"] != eval_seed(seed, i)
        for i, r in enumerate(rows)
    ):
        raise ValueError("Invalid evaluation cohort")
    verify(rows, level, 3)
    schema = Runs(1, 0, character="defect", ascension=level).schema
    s = {c.name: c.offset for c in schema["scalars"].columns}
    boss = schema.code("room_symbol", "BOSS")
    elite = schema.code("room_symbol", "ELITE")
    keys = [s[f"{color}_key"] for color in ("emerald", "ruby", "sapphire")]
    combat = schema.code("decision_kind", "COMBAT_TURN")
    route = schema.code("decision_kind", "MAP")
    deck = schema.code("loc", "DECK")
    results = {}
    counts = Counter()
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
        obs = schema.alloc_rows(int(offsets[-1]), ("scalars", "mask", "cards"))
        replay_games(
            config_for("defect", ascension=level),
            [r["game_seed"] for r in batch],
            [a for r in batch for a in r["actions"]],
            offsets,
            None,
            obs,
            num_threads=4,
        )
        for i, r in enumerate(batch):
            st = obs["scalars"][offsets[i] : offsets[i + 1]]
            act, kind = st[:, s["act"]], st[:, s["decision_kind"]]
            fight = (kind == combat) & (st[:, s["room_kind"]] == boss)
            first = np.flatnonzero((act == 1) & fight)
            won = bool((act == 2).any())
            if won != r.get("act1_boss_won", False):
                raise ValueError("Act 1 mismatch")
            prefix = r["actions"][: first[-1] + 1] if won else r["actions"]
            result = {
                "Act 1": won,
                "City boss": bool(((act == 2) & fight).any()),
                "Act 2": bool((act == 3).any()),
                "Beyond boss": bool(((act == 3) & fight).any()),
                "Act 3": r["clear"],
            }
            results[level, r["game_seed"]] = (prefix, result)
            counts.update(result)
            for stage in (2, 3):
                entries = np.flatnonzero(act == stage)
                if len(entries):
                    counts[f"Act {stage} starts with green"] += int(
                        st[entries[0], s["emerald_key"]]
                    )
                encounters = np.flatnonzero((act == stage) & fight)
                if len(encounters):
                    name = BOSSES[st[encounters[0], s["act_boss_id"]]]
                    counts[f"{name} starts"] += 1
                    counts[f"{name} act clears"] += int(result[f"Act {stage}"])
                    if stage == 3:
                        first_boss = st[encounters[0]]
                        counts["Beyond boss with all keys"] += int(first_boss[keys].all())
                        counts["Beyond boss HP"] += int(first_boss[s["hp"]])
                        counts["Second boss"] += int((st[encounters, s["floor"]] == 51).any())
            third = (act == 3) & (kind == combat)
            elites = third & (st[:, s["room_kind"]] == elite)
            counts["Beyond elites"] += len(set(st[elites, s["floor"]]))
            counts["Beyond elite defeats"] += int(
                not r["clear"] and elites.any() and st[elites, s["floor"]][-1] == st[-1, s["floor"]]
            )
            for floor in (32, 49):
                snapshots = np.flatnonzero((kind == route) & (st[:, s["floor"]] == floor))
                if not len(snapshots):
                    continue
                j = snapshots[-1]
                cards = obs["cards"][offsets[i] + j]
                names = {CARDS[c[0]] for c in cards[cards[:, 1] == deck]}
                if sum(cards[cards[:, 1] == deck, 3]) != st[j, s["deck_size"]]:
                    raise ValueError("Incomplete deck")
                counts[f"floor {floor}"] += 1
                counts[f"Focus + Frost {floor}"] += int(
                    bool(names.intersection(FROST))
                    and bool(names.intersection(("Defragment", "Biased Cognition")))
                )
    print(path, level, dict(counts), flush=True)
    return results


def compare(before, after, *, routes=False):
    if not before or before.keys() != after.keys():
        raise ValueError("Unpaired seeds")
    delta = Counter()
    for key, (prefix, result) in before.items():
        other, updated = after[key]
        if prefix != other:
            if not routes:
                raise ValueError("Different Act 1 approach")
            delta["Act 1", "changed"] += 1
        for battle, clear in (("City boss", "Act 2"), ("Beyond boss", "Act 3")):
            if result.get(battle) and updated.get(battle):
                delta[battle, "both entered"] += 1
                delta[battle, "before wins"] += int(result[clear])
                delta[battle, "after wins"] += int(updated[clear])
        for label, old in result.items():
            if old != updated[label]:
                delta[label, "lost" if old else "gained"] += 1
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--routes",
        action="store_true",
        help="also allow and count changes before the first boss reward",
    )
    args = parser.parse_args()
    print(compare(load(args.before), load(args.after), routes=args.routes))
