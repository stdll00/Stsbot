"""Learn Silent Act I card values against skipping, on paired hypothetical futures."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games, train_seed
from sts_env._native import EnvEpisode

from scripts.silent_credit_train import siblings, simulate
from scripts.silent_forecast import CONFIG, DATA, Pilot
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView
from stsbot.cli import positive

TRAIN = 918314
DRAWS = 3
WINDOWS = ((1, 4), (5, 9), (10, 15))


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as source:
        yield from map(json.loads, source)


def parents(path):
    rows = list(read(path))
    if not rows:
        raise ValueError("Empty training panel")
    for i, row in enumerate(rows):
        if (
            row["index"] != i
            or row["split"] != "train"
            or row["seed"] != TRAIN
            or row["variant"] != "control"
            or row.get("swap")
            or row["game_seed"] != str(train_seed(TRAIN, i, 0))
            or row["ascension"] != 20
            or row["start_floor"]
            or row["illegal_actions"]
        ):
            raise ValueError("Expected consecutive unselected Silent A20H training starts")
    return rows


def forks(schema, runs):
    """Take the first eligible public card offer in each window, regardless of the final result."""
    view = RewardView(schema)
    for r in runs:
        i, seed, actions = r["index"], int(r["game_seed"]), r["actions"]
        n = len(actions)
        out = schema.alloc_rows(n, tables=("scalars", "mask"))
        replay = replay_games(CONFIG, [seed], actions, [0, n], None, out, num_threads=1)
        if replay["status"][0] or not replay["terminated"][0] or replay["t"][0] != n:
            raise ValueError("Invalid training prefix")
        st = out["scalars"]
        valid = (st[:, view.s["decision_kind"]] == view.reward) & (out["mask"].sum(1) > 1)
        floor = st[:, view.s["floor"]]
        episode = EnvEpisode(CONFIG, seed)
        pos = 0
        for lo, hi in WINDOWS:
            for t in np.flatnonzero(valid & (floor >= lo) & (floor <= hi)).tolist():
                for move in actions[pos:t]:
                    if episode.step(move):
                        raise ValueError("Parent ended before reward")
                pos = t
                row = view.describe(episode.observation(), 0)
                if not row or actions[t] not in row["choices"]:
                    continue
                row.update(parent=i, step=t, prior=actions[t], worlds=[])
                seeds = [int(train_seed(918421, i, 16 * t + j)) for j in range(DRAWS)]
                yield episode, row, seeds
                break


def tasks(stream):
    for episode, row, seeds in stream:
        yield from siblings(episode, row, seeds)


def checked(stream, path):
    for (_, expected, seeds), row in zip(stream, read(path), strict=True):
        worlds = row.pop("worlds")
        if dict(row, worlds=[]) != expected:
            raise ValueError("Unexpected parent, choices or observed state")
        if [w["seed"] for w in worlds] != list(map(str, seeds)):
            raise ValueError("Wrong resampling schedule")
        yield dict(row, worlds=worlds)


def utility(result, floor):
    f, act, outcome, killed = result
    if (
        not floor <= f <= 57
        or act not in (1, 2, 3, 4)
        or outcome not in ("VICTORY", "DEATH", "TURN_CAP", "STALLED", "DECISION_CAP")
        or killed not in (0, 1)
        or (killed and (outcome != "VICTORY" or act != 4 or f != 57))
    ):
        raise ValueError("Invalid continuation")
    # Dense credit for progress while wins are rare. Report Heart kills separately.
    return (
        0.25 * f / 30
        + 0.65 * (f >= 17)
        + 0.20 * (f >= 33)
        + 0.22 * (f >= 34)
        + 0.35 * (f >= 50)
        + 0.35 * (f >= 51)
        + 0.50 * (act == 4)
        + killed
    )


def fit(rows):
    counts, sums = Counter(), Counter()
    offers = branches = 0
    for row in rows:
        names = row["names"]
        if names.count("") != 1 or len(names) < 2 or len(row["worlds"]) != DRAWS:
            raise ValueError("Missing skip, choices or worlds")
        offers += 1
        for world in row["worlds"]:
            if len(world["results"]) != len(names):
                raise ValueError("Incomplete comparison")
            outcomes = [utility(result, row["floor"]) for result in world["results"]]
            skip = outcomes[names.index("")]
            branches += len(outcomes)
            for name, score in zip(names, outcomes, strict=True):
                if name:
                    counts[name] += 1
                    sums[name] += score - skip
    if not counts:
        raise ValueError("No card comparisons")
    # Shrink sparse estimates toward zero with 60 neutral observations.
    return {
        "offers": offers,
        "branches": branches,
        "trials": DRAWS,
        "pairs": dict(sorted(counts.items())),
        "values": {k: round(100 * sums[k] / (counts[k] + 60), 6) for k in sorted(counts)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("collect", "fit", "check"))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--shards", type=positive, default=4)
    p.add_argument("--part", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    source = parents(args.data / "parents.jsonl.gz")
    if not 0 <= args.part < args.shards <= len(source):
        p.error("Invalid shard range")

    def part(i):
        return args.data / f"cards-{i}.jsonl.gz"

    if args.command == "collect":
        sim = Pilot(192, "control")
        stream = forks(sim.game.schema, source[args.part :: args.shards])
        simulate(sim, tasks(stream), part(args.part))
        return
    schema = Runs(1, 2026, character="silent").schema
    rows = (
        row
        for i in range(args.shards)
        for row in checked(forks(schema, source[i :: args.shards]), part(i))
    )
    policy = fit(rows)
    path = args.data / "draft.json"
    if args.command == "fit":
        path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf8")
    elif json.loads(path.read_text(encoding="utf8")) != policy:
        raise ValueError("Fitted policy differs from stored values")
    print(policy["offers"], "offers", policy["branches"], "rollouts")


if __name__ == "__main__":
    main()
