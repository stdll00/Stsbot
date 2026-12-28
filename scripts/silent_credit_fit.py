"""Fit the change in outcomes within each matched Silent reward decision."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sts_env import train_seed
from sts_env._native import EnvEpisode

from scripts.model_versions import MODELS, V1_7_MODELS
from scripts.silent_credit_train import ROOT
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_credit import RewardView, design, recommend
from stsbot.cli import positive, seed_value

METRICS = ("act3", "boss", "clear", "heart_killed")
IMPORTANCE = np.array([0.15, 0.20, 0.55, 0.10])


def targets(row):
    """Never drop failed continuations, even if they died before an earlier milestone."""
    worlds = []
    if not row["worlds"] or row["names"].count("") != 1:
        raise ValueError("Missing skip or continuations")
    for world in row["worlds"]:
        if len(world["results"]) != len(row["choices"]) or None in world["results"]:
            raise ValueError("Incomplete comparison")
        outcomes = []
        for floor, act, outcome, killed in world["results"]:
            if outcome in ("NONE", "ENGINE_ERROR", "UNIMPLEMENTED") or floor < row["floor"]:
                raise ValueError("Invalid result")
            clear = act == 4 or (act == 3 and outcome == "VICTORY")
            outcomes.append([act >= 3, floor >= 50, clear, killed])
        worlds.append(outcomes)
    return np.mean(worlds, axis=0)


def read(folder, seed, shards):
    with gzip.open(folder / "parents.jsonl.gz", "rt") as f:
        parents = list(map(json.loads, f))
    for i, p in enumerate(parents):
        if p["index"] != i or p["ascension"] != 0 or int(p["game_seed"]) != train_seed(seed, i, 0):
            raise ValueError("Unexpected training parent")
    seen = set()
    rows = []
    for shard in range(shards):
        with gzip.open(folder / f"branches-{shard}.jsonl.gz", "rt") as f:
            for row in map(json.loads, f):
                i, t = row["parent"], row["step"]
                key = i, t
                if (
                    key in seen
                    or i % shards != shard
                    or not 0 <= i < len(parents)
                    or not 0 <= t < len(parents[i]["actions"])
                    or parents[i]["actions"][t] != row["prior"]
                    or row["prior"] not in row["choices"]
                    or len(set(row["choices"])) != len(row["names"])
                    or len(row["choices"]) != len(row["names"])
                ):
                    raise ValueError("Duplicate or mismatched reward")
                seen.add(key)
                repeats = len(row["worlds"])
                if any(
                    int(w["seed"]) != train_seed(seed, i, 1 + t * repeats + k)
                    for k, w in enumerate(row["worlds"])
                ):
                    raise ValueError("Unexpected continuation seed")
                rows.append(row)
    rows.sort(key=lambda r: (r["parent"], r["step"]))
    view = RewardView(Runs(1, 0, character="silent", ascension=0).schema)
    config = config_for("silent", ascension=0)
    current = None
    for row in rows:
        i, t = row["parent"], row["step"]
        if i != current:
            episode = EnvEpisode(config, int(parents[i]["game_seed"]))
            current, pos = i, 0
        for action in parents[i]["actions"][pos:t]:
            if episode.step(action):
                raise ValueError("Parent ended before offer")
        pos = t
        original = view.describe(episode.observation(), 0)
        if original is None or any(row[k] != v for k, v in original.items()):
            raise ValueError("Offer differs from recorded state")
    return rows


def _products(rows, ids, target, encode, dimensions):
    # Center both X and Y within each offer. This removes the intercept for
    # that exact starting deck, encounter history, health and future world.
    gram = np.zeros((len(ids), len(ids)))
    cross = np.zeros((len(ids), dimensions))
    for start in range(0, len(rows), 384):
        block = rows[start : start + 384]
        n = sum(len(r["choices"]) for r in block)
        x = np.zeros((n, len(ids)))
        y = np.zeros((n, dimensions))
        i = 0
        for row in block:
            first = i
            for _, features in zip(row["choices"], encode(row), strict=True):
                for k, v in features.items():
                    x[i, ids[k]] = v
                i += 1
            if i - first < 2:
                raise ValueError("Expected at least two alternatives")
            y[first:i] = target(row)
            weight = np.sqrt(len(row["worlds"]) / (i - first - 1))
            for part in (x[first:i], y[first:i]):
                part -= part.mean(0)
                part *= weight
        gram += x.T @ x
        cross += x.T @ y
    return gram, cross


def fit_folds(
    groups,
    ridge,
    *,
    target=targets,
    importance=IMPORTANCE,
    encode=design,
    decimals=9,
    history=(),
    history_weight=1.0,
):
    """Fit each fold with optional, disjoint earlier observations shared by all folds."""
    if not np.isfinite(history_weight) or history_weight <= 0:
        raise ValueError("Expected a finite positive history weight")
    keys = sorted({k for rows in (*groups, history) for r in rows for x in encode(r) for k in x})
    ids = {k: j for j, k in enumerate(keys)}
    products = [_products(rows, ids, target, encode, len(importance)) for rows in groups]
    if history:
        prior_xx, prior_xy = _products(history, ids, target, encode, len(importance))

    def solve(held_out):
        gram = ridge * np.eye(len(ids))
        cross = np.zeros((len(ids), len(importance)))
        if history:
            gram += history_weight * prior_xx
            cross += history_weight * prior_xy
        for index, (xx, xy) in enumerate(products):
            if index != held_out:
                gram += xx
                cross += xy
        values = np.linalg.solve(gram, cross) @ importance
        return {key: round(float(v), decimals) for key, v in zip(keys, values, strict=True)}

    folds = [solve(i) for i in range(len(groups))] if len(groups) > 1 else []
    return folds, solve(None)


def fit(rows, ridge=32, **kwargs):
    return fit_folds([list(rows)], ridge, **kwargs)[1]


def measure(rows, policy):
    changed = 0
    delta = np.zeros(len(METRICS))
    for row in rows:
        old = row["prior"]
        action, _ = recommend(row, old, policy)
        if action != old:
            y = targets(row)
            delta += y[row["choices"].index(action)] - y[row["choices"].index(old)]
            changed += 1
    return {
        "first_floor": policy["first_floor"],
        "margin": policy["margin"],
        "changed": changed,
        "delta": dict(zip(METRICS, delta.tolist(), strict=True)),
        "utility": round(float(delta @ IMPORTANCE), 6),
    }


def pairs(rows):
    """Actual matched Act 3 clears gained or lost against skipping, by card."""
    counts = defaultdict(Counter)
    for row in rows:
        skip = row["names"].index("")
        for w in row["worlds"]:
            outcomes = targets(dict(row, worlds=[w]))[:, 2]
            for j, name in enumerate(row["names"]):
                if name:
                    counts[name][int(outcomes[j] - outcomes[skip])] += 1
    return {
        name: {"gained": c[1], "tied": c[0], "lost": c[-1]} for name, c in sorted(counts.items())
    }


def train(folder, seed, shards):
    rows = read(folder, seed, shards)
    # No two decisions from a single run can straddle the split.
    train = [r for r in rows if r["parent"] % 5]
    dev = [r for r in rows if not r["parent"] % 5]
    if not train or not dev:
        raise ValueError("Expected both parent splits")
    weights = fit(train)
    trials = [
        measure(dev, {"weights": weights, "first_floor": f, "margin": m})
        for f in (1, 16, 34)
        for m in (2, 4, 6)
    ]
    chosen = max(trials, key=lambda t: (t["utility"], -t["changed"], t["margin"]))
    policy = {"weights": weights, "first_floor": chosen["first_floor"], "margin": chosen["margin"]}
    info = {
        "seed": seed,
        "sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (
                ("parents", V1_7_MODELS["silent"]),
                ("continuation", MODELS["silent"]),
            )
        },
        "importance": dict(zip(METRICS, IMPORTANCE.tolist(), strict=True)),
        "ridge": 32,
        "train": len(train),
        "dev": len(dev),
        "branches": sum(len(r["choices"]) * len(r["worlds"]) for r in rows),
        "paired_differences": sum(int(np.ptp(targets(r)[:, 2]) > 0) for r in rows),
        "trials": trials,
        "selected": chosen,
    }
    print(json.dumps(info, indent=2))
    for name, data in (("policy", policy), ("fit", info), ("pairs", pairs(train))):
        (folder / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--seed", type=seed_value, default=681201)
    parser.add_argument("--shards", type=positive, default=2)
    args = parser.parse_args()
    train(args.output, args.seed, args.shards)
