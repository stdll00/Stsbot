"""Replay paired Neow runs and report boss wins separately from Act 3 entries."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.defect_continuation import resume
from scripts.defect_credit import verify
from stsbot.a20.defect_act1 import CAMP
from stsbot.a20.defect_boss import BOSSES
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import SOURCE, VERB
from stsbot.cli import positive


def load(path, workers=None, act3=None):
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    level = rows[0]["ascension"]
    master = rows[0]["seed"]
    for i, r in enumerate(rows):
        if (
            r["seed"] != master
            or r["ascension"] != level
            or r["index"] != i
            or r["game_seed"] != eval_seed(master, i)
        ):
            raise ValueError("Mixed or non-contiguous evaluation cohort")
    verify(rows, level, 2)
    schema = Runs(1, 0, character="defect", ascension=level).schema
    s = {c.name: c.offset for c in schema["scalars"].columns}
    elite = schema.code("room_symbol", "ELITE")
    boss = schema.code("room_symbol", "BOSS")
    combat = schema.code("decision_kind", "COMBAT_TURN")
    camp = schema.code("decision_kind", "CAMPFIRE")
    counts = Counter()
    outcomes = {}
    prefixes = []
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
        obs = schema.alloc_rows(int(offsets[-1]), ("scalars", "options", "mask"))
        replay_games(
            config_for("defect", ascension=level),
            [r["game_seed"] for r in batch],
            [a for r in batch for a in r["actions"]],
            offsets,
            None,
            obs,
            num_threads=4,
        )
        for i, row in enumerate(batch):
            state = obs["scalars"][offsets[i] : offsets[i + 1]]
            first = state[state[:, s["act"]] == 1]
            fights = first[first[:, s["decision_kind"]] == combat]
            encounter = fights[fights[:, s["room_kind"]] == boss]
            # Verify the recorded boss_won event independently by requiring
            # the replay to actually move into the City.
            won = bool((state[:, s["act"]] == 2).any())
            name = BOSSES[encounter[0, s["act_boss_id"]]] if len(encounter) else None
            if name != row.get("act1_boss") or won != row.get("act1_boss_won", False):
                raise ValueError(f"Boss result mismatch at {row['index']}")
            if name and workers:
                start_turn = np.flatnonzero(
                    (state[:, s["act"]] == 1)
                    & (state[:, s["room_kind"]] == boss)
                    & (state[:, s["decision_kind"]] == combat)
                )[0]
                prefixes.append(dict(row, actions=row["actions"][:start_turn]))
            if name:
                counts[name] += 1
                counts[name + " won"] += won
                counts["entered"] += 1
            counts["won"] += won
            counts["elites"] += len(set(fights[fights[:, s["room_kind"]] == elite, s["floor"]]))
            city = state[(state[:, s["act"]] == 2) & (state[:, s["decision_kind"]] == combat)]
            counts["city elites"] += len(set(city[city[:, s["room_kind"]] == elite, s["floor"]]))
            counts["city boss entries"] += int((city[:, s["room_kind"]] == boss).any())
            for j in np.flatnonzero(state[:, s["decision_kind"]] == camp):
                a = row["actions"][j]
                if VERB[a] == "CHOOSE_OPTION":
                    option = obs["options"][offsets[i] + j, SOURCE[a], 1]
                    if CAMP[option] == "SmithOption":
                        counts[f"act {state[j, s['act']]} smith"] += 1
            counts["act3"] += row["clear"]
            outcomes[row["game_seed"]] = (won, row["clear"])
    print(path, "A", level, len(rows), dict(counts))
    if workers:
        # Hold the entire approach fixed, including current HP, deck, potions and relics.
        with ProcessPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(resume, prefixes[i : i + 64], level, 1, "defect-act1")
                for i in range(0, len(prefixes), 64)
            ]
            results = [row for job in jobs for row in job.result()]
        delta = Counter()
        joined = []
        for old, new in zip(prefixes, results, strict=True):
            if (
                old["game_seed"] != new["game_seed"]
                or old["act1_boss"] != new["act1_boss"]
                or old["act1_boss_hp"] != new["act1_boss_hp"]
            ):
                raise ValueError("Boss prefix mismatch")
            delta[old["act1_boss"], int(new["clear"]) - int(old.get("act1_boss_won", False))] += 1
            joined.append(dict(new, actions=old["actions"] + new["actions"]))
        verify(joined, level)
        print("Combat alone", sum(r["clear"] for r in joined), "/", len(joined), dict(delta))
    if act3:
        # Use the same PR 3 continuation for historical comparisons. Continue survivors
        # but count each earlier loss against the original cohort.
        survivors = [r for r in rows if r["clear"]]
        with ProcessPoolExecutor(act3) as pool:
            jobs = [
                pool.submit(resume, survivors[i : i + 64], level, 3, "defect-act1", merged=True)
                for i in range(0, len(survivors), 64)
            ]
            continuations = [row for job in jobs for row in job.result()]
        traces = []
        for old, new in zip(survivors, continuations, strict=True):
            if old["game_seed"] != new["game_seed"]:
                raise ValueError("City prefix mismatch")
            traces.append(dict(new, actions=old["actions"] + new["actions"]))
        verify(traces, level, 3)
        cleared = {r["game_seed"] for r in traces if r["clear"]}
        print("Through Act 3", len(cleared), "/", len(rows))
        outcomes = {k: (*v, k in cleared) for k, v in outcomes.items()}
    return (level, master), outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--refight",
        type=positive,
        metavar="WORKERS",
        help="also replay the old boss entries with the new combat policy",
    )
    parser.add_argument(
        "--act3", type=positive, metavar="WORKERS", help="also continue through Act 3"
    )
    args = parser.parse_args()
    a, before = load(args.before, args.refight, args.act3)
    b, after = load(args.after, act3=args.act3)
    if a != b or before.keys() != after.keys():
        raise ValueError("Unpaired cohorts")
    metrics = ["Boss wins", "Act 3 entries"]
    if args.act3:
        metrics.append("Act 3 clears")
    for j, name in enumerate(metrics):
        delta = Counter(int(after[k][j]) - int(before[k][j]) for k in before)
        print(name, "gained", delta[1], "lost", delta[-1])


if __name__ == "__main__":
    main()
