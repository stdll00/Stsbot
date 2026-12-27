"""Compare the Defect's Act 2 boss rewards against skip through the Act 3 boss."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import train_seed

from scripts.defect_act1 import MODEL, finish
from scripts.defect_credit import fit, verify
from scripts.defect_rare import continue_offers, reward_positions
from stsbot.a20.defect_city import deck_counts, features, recommend
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.student import Student
from stsbot.cli import positive, seed_value


def parents(task, *, level=0):
    seed, indices = task
    torch.set_num_threads(1)
    rows = [
        {
            "seed": seed,
            "index": i,
            "game_seed": int(train_seed(seed, 0, i)),
            "ascension": level,
            "actions": [],
        }
        for i in indices
    ]
    games = Runs(len(rows), seed, [r["game_seed"] for r in rows], "defect", ascension=level)
    policy = SmallPolicy(games, Student.load(MODEL, "defect"), "defect-act1")
    if level == 20:
        policy.defect.use_pre_heart_policy()
    else:
        policy.defect.use_beyond_policy()
    return finish(games, policy, rows, target=2)


def offers(batch, *, level=0):
    groups = []
    for parent, step, choices, obs, i, schema in reward_positions(batch, level, 33):
        prior = parent["actions"][step]
        if prior not in choices:
            continue  # e.g. Singing Bowl
        deck = deck_counts(obs["cards"][i], schema.code("loc", "DECK"))
        state = obs["scalars"][i]
        if deck.total() != state[schema.col("scalars", "deck_size")]:
            raise ValueError("Incomplete deck")
        energy = state[schema.col("scalars", "energy_master")]
        groups.append(
            {
                "game_seed": parent["game_seed"],
                "index": parent["index"],
                "actions": parent["actions"][:step],
                "prior": prior,
                "design": features(choices, prior, deck, energy),
                "branches": [{"action": a, "card": c} for a, c in choices.items()],
            }
        )
    return groups


def branch(batch, *, level=0):
    groups = offers(batch, level=level)
    continue_offers(groups, level=level, act=2, target=4 if level == 20 else None)
    # The parent file already holds the prefix.
    return [
        {"game_seed": g["game_seed"], "step": len(g["actions"]), "branches": g["branches"]}
        for g in groups
    ]


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def batches(rows, *, level=0):
    if not rows:
        raise ValueError("No training parents")
    for i, r in enumerate(rows):
        if (
            r["ascension"] != level
            or r["index"] != i
            or r["seed"] != rows[0]["seed"]
            or r["game_seed"] != train_seed(r["seed"], 0, i)
        ):
            raise ValueError(f"Invalid A{level} training cohort")
    winners = [r for r in rows if r["clear"]]
    return [winners[i : i + 40] for i in range(0, len(winners), 40)]


def match_offers(rows, trials, level):
    """Verify training prefixes and match trials to every legal card and skip."""
    tasks = batches(rows, level=level)
    verify(rows, level, 2)
    groups = []
    expected = (g for batch in tasks for g in offers(batch, level=level))
    for g, trial in zip(expected, trials, strict=True):
        if (
            g["game_seed"] != trial["game_seed"]
            or len(g["actions"]) != trial["step"]
            or [(b["action"], b["card"]) for b in g["branches"]]
            != [(b["action"], b["card"]) for b in trial["branches"]]
        ):
            raise ValueError("Mismatched prefix, card or skip")
        groups.append(dict(g, branches=trial["branches"], ascension=level))
    if not groups:
        raise ValueError("No matched offers")
    return groups


def validate(rows, trials):
    """Replay the parents and every forced alternative before fitting any score."""
    groups = match_offers(rows, trials, 0)
    for i in range(0, len(groups), 32):
        verify(
            [
                dict(
                    b, game_seed=g["game_seed"], actions=g["actions"] + [b["action"]] + b["actions"]
                )
                for g in groups[i : i + 32]
                for b in g["branches"]
            ],
            0,
            3,
        )
    return groups


def weights(groups, *, label="clear"):
    """Fit within-offer differences so a strong parent cannot inflate all its cards."""
    keys = sorted({k for g in groups for row in g["design"].values() for k in row})
    columns = {k: i for i, k in enumerate(keys)}
    count = sum(len(g["branches"]) for g in groups)
    x = np.zeros((count, len(keys)))
    y = np.zeros(count)
    i = 0
    for group in groups:
        start = i
        for b in group["branches"]:
            for k, value in group["design"][b["action"]].items():
                x[i, columns[k]] = value
            y[i] = b[label]
            i += 1
        x[start:i] -= x[start:i].mean(axis=0)
        y[start:i] -= y[start:i].mean()
    beta = np.linalg.solve(x.T @ x + 20 * np.eye(len(keys)), x.T @ y)
    return {k: round(float(v), 8) for k, v in zip(keys, beta, strict=True)}


def cross_check(groups):
    """Hold each seed out once, including all its sibling outcomes."""
    changed = gained = lost = 0
    for fold in range(5):
        model = weights([g for g in groups if g["index"] % 5 != fold])
        for g in groups:
            if g["index"] % 5 != fold:
                continue
            prior = g["prior"]
            pick = recommend(g["design"], prior, model)
            outcomes = {b["action"]: b["clear"] for b in g["branches"]}
            changed += pick != prior
            gained += outcomes[pick] and not outcomes[prior]
            lost += outcomes[prior] and not outcomes[pick]
    return {"changed": changed, "gained": gained, "lost": lost}


def write(path, worker, tasks, n):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(n) as pool, gzip.open(path, "wt", encoding="utf8") as f:
        count = 0
        for batch in pool.map(worker, tasks):
            for record in batch:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
            f.flush()
            count += len(batch)
            print(f"{path}: {count}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("collect", "branch", "fit"))
    p.add_argument("--parents", type=Path, required=True)
    p.add_argument("--trials", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=positive, default=8)
    p.add_argument("--seed", type=seed_value, default=61703)
    p.add_argument("--episodes", type=positive, default=2048)
    args = p.parse_args()
    if args.mode == "collect":
        tasks = [
            (args.seed, range(i, min(i + 128, args.episodes))) for i in range(0, args.episodes, 128)
        ]
        write(args.parents, parents, tasks, args.workers)
        return
    if args.trials is None:
        p.error("--trials required for branch and fit")
    rows = read(args.parents)
    if args.mode == "branch":
        write(args.trials, branch, batches(rows), args.workers)
        return
    if not args.output:
        p.error("--output required for fit")
    groups = validate(rows, read(args.trials))
    params = fit(groups)
    params["weights"] = weights(groups)
    print(f"Verified {len(groups)} offers. Out of fold: {cross_check(groups)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(params, sort_keys=True, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
