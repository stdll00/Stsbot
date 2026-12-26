"""Replay matched interventions, then learn smoothed clear-rate differences vs skip."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_episodes, train_seed, vocab_names
from sts_env.replay import OK, UNFINISHED

from stsbot.a20.defect_act1 import offers
from stsbot.a20.environment import Runs, config_for


def verify(rows, level, target=1):
    """Reconstruct outcomes from actions alone, including the last act transition."""
    schema = Runs(1, 0, character="defect", ascension=level).schema
    act = schema.col("scalars", "act")
    for start in range(0, len(rows), 128):
        batch = rows[start : start + 128]
        episodes, result = replay_episodes(
            config_for("defect", ascension=level),
            [r["game_seed"] for r in batch],
            [a for r in batch for a in r["actions"]],
            np.cumsum([0] + [len(r["actions"]) for r in batch]),
            None,
            num_threads=4,
        )
        for i, (row, episode) in enumerate(zip(batch, episodes, strict=True)):
            status = result["status"][i]
            if status == UNFINISHED and episode.observation()["scalars"][0, act] == target + 1:
                outcome = "ADVANCE"
            elif status == OK and result["terminated"][i] and not result["truncated"][i]:
                outcome = schema.enums["outcome"][result["outcome"][i]]
            else:
                raise ValueError(f"Invalid replay for {row['game_seed']}")
            if outcome != row["outcome"] or row["clear"] != (outcome in ("ADVANCE", "VICTORY")):
                raise ValueError(f"Incorrect outcome for {row['game_seed']}")


def validate(groups):
    """Reject evaluation seeds, duplicate starts, missing siblings or mislabeled traces."""
    level = groups[0]["ascension"]
    schema = Runs(1, 0, character="defect", ascension=level).schema
    reward = schema.code("decision_kind", "CARD_REWARD")
    seen = set()
    rows = []
    for group in groups:
        seed = group["game_seed"]
        if (
            group["seed"] != groups[0]["seed"]
            or seed != train_seed(group["seed"], 0, group["index"])
            or seed in seen
            or group["ascension"] != level
        ):
            raise ValueError("Invalid training seed or cohort")
        seen.add(seed)
        prefix = group["actions"]
        episodes, _ = replay_episodes(
            config_for("defect", ascension=level),
            [seed],
            prefix,
            [0, len(prefix)],
            None,
            num_threads=1,
        )
        if episodes[0] is None:
            raise ValueError("Invalid action prefix")
        obs = episodes[0].observation()
        state = obs["scalars"][0]
        if (
            state[schema.col("scalars", "decision_kind")] != reward
            or state[schema.col("scalars", "act")] != 1
            or state[schema.col("scalars", "floor")] not in range(1, 16)
        ):
            raise ValueError("Not an Act 1 reward")
        boss = vocab_names()["encounter"][state[schema.col("scalars", "act_boss_id")] - 1]
        if group["boss"] != boss:
            raise ValueError("Mismatched boss")
        options = offers(obs, 0)
        branches = group["branches"]
        if (
            len(options) != len(branches)
            or "SKIP" not in options.values()
            or options != {b["action"]: b["card"] for b in branches}
        ):
            raise ValueError("Incomplete or mismatched offer")
        for b in branches:
            if not b["actions"] or b["actions"][0] != b["action"]:
                raise ValueError("Wrong intervention")
            rows.append(dict(b, game_seed=seed, actions=prefix + b["actions"]))
    verify(rows, level)


def fit(groups):
    counts = defaultdict(Counter)
    for group in groups:
        branches = group["branches"]
        skip = next(b["clear"] for b in branches if b["card"] == "SKIP")
        for b in branches:
            if b["card"] == "SKIP":
                continue
            counts[b["card"]][int(b["clear"]) - int(skip)] += 1
    # 40 neutral pairs pull low-support estimates toward the student.
    gain = {name: round((c[1] - c[-1]) / (c.total() + 40), 6) for name, c in counts.items()}
    return {
        "ascension": groups[0]["ascension"],
        "groups": len(groups),
        "gain": gain,
        "pairs": {name: [c[1], c[0], c[-1]] for name, c in counts.items()},
    }


def fit_boss(groups, city):
    """Shrink sparse boss-specific pairs toward the pooled Act 1 estimate.

    A branch that died in Act 1 also failed to reach Act 3. Never condition
    the second difference on both alternatives surviving the first fight.
    """
    city = dict(city)
    pooled = fit(groups)["gain"]
    local = defaultdict(lambda: defaultdict(Counter))
    future = defaultdict(Counter)
    for group in groups:
        scores = {}
        for b in group["branches"]:
            advanced = city.pop((group["game_seed"], b["action"])) if b["clear"] else False
            scores[b["action"]] = (int(b["clear"]), int(advanced))
        skip = next(scores[b["action"]] for b in group["branches"] if b["card"] == "SKIP")
        for b in group["branches"]:
            if b["card"] == "SKIP":
                continue
            won, advanced = scores[b["action"]]
            local[group["boss"]][b["card"]][won - skip[0]] += 1
            future[b["card"]][advanced - skip[1]] += 1
    if city:
        raise ValueError("Unexpected continuation")
    return {
        "act1": {
            boss: {
                card: round((c[1] - c[-1] + 50 * pooled[card]) / (c.total() + 50), 6)
                for card, c in cards.items()
            }
            for boss, cards in local.items()
        },
        "act2": {card: round((c[1] - c[-1]) / (c.total() + 80), 6) for card, c in future.items()},
    }


def check_city(groups, path):
    """Replay from Neow across the join, including all surviving siblings."""
    with gzip.open(path, "rt") as f:
        records = [json.loads(line) for line in f]
    by_key = {(r["game_seed"], r["action"]): r for r in records}
    if len(by_key) != len(records):
        raise ValueError("Duplicate continuation")
    joined = []
    for group in groups:
        for b in group["branches"]:
            if b["clear"]:
                key = (group["game_seed"], b["action"])
                if key not in by_key:
                    raise ValueError("Missing continuation")
                row = by_key[key]
                joined.append(dict(row, actions=group["actions"] + b["actions"] + row["actions"]))
    verify(joined, 20, 2)
    return {k: r["clear"] for k, r in by_key.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--output", type=Path, help="fit from training branches; omit to verify evaluation runs"
    )
    parser.add_argument("--target", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--city", type=Path, help="Act 2 continuations for boss-aware drafting")
    args = parser.parse_args()
    if args.city and not args.output:
        parser.error("--city requires --output")
    with gzip.open(args.input, "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    if not rows:
        parser.error("no records")
    if args.output:
        validate(rows)
        params = fit_boss(rows, check_city(rows, args.city)) if args.city else fit(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(params, sort_keys=True, indent=2) + "\n", encoding="utf8")
        print(f"Verified {len(rows)} offers")
    else:
        level = rows[0]["ascension"]
        for i, row in enumerate(rows):
            if (
                row["seed"] != rows[0]["seed"]
                or row["ascension"] != level
                or row["index"] != i
                or row["game_seed"] != eval_seed(rows[0]["seed"], i)
            ):
                raise ValueError("Invalid evaluation cohort")
        verify(rows, level, args.target)
        print(f"Verified {sum(r['clear'] for r in rows)}/{len(rows)} clears on A{level}")


if __name__ == "__main__":
    main()
