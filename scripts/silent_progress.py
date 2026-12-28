"""Update the Silent reward policy from two disjoint generations of matched A0 decisions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.silent_ascent import A0_PRESETS, OFFER_SCORES
from scripts.silent_battles import training_runs
from scripts.silent_credit_fit import fit_folds
from scripts.silent_offers import measure_policies, offers, outcomes, read_matched
from stsbot.a20.environment import Runs
from stsbot.cli import seed_value

IMPORTANCE = {
    "act2": 0.12,
    "act3": 0.21,
    "floor50": 0.21,
    "clear": 0.85,
    "heart": 0.20,
    "kill": 0.60,
}
HISTORY_WEIGHT = 0.4
OBJECTIVES = {
    "progress": (IMPORTANCE, 2.5),
    "win": (dict(IMPORTANCE, act2=0.0, act3=0.0, floor50=0.0, clear=1.0, kill=0.5), 1.5),
}


def progress(row):
    """Count progress and final results in every world, including failed runs."""
    values = []
    for world in row["worlds"]:
        values.append(
            [
                (act >= 2, act >= 3, floor >= 50, *end)
                for (floor, act, _, _), end in zip(world["results"], outcomes(world), strict=True)
            ]
        )
    return np.mean(values, axis=0)


def learn(history, rows, *, objective="progress"):
    """Hold out whole runs of the newer generation. Only those runs are scored."""
    groups = [[r for r in rows if r["parent"] % 5 == i] for i in range(5)]
    if not history or not all(groups):
        raise ValueError("Expected history and five nonempty training folds")
    importance, margin = OBJECTIVES[objective]
    spec = {"first_floor": 1, "margin": margin, "ridge": 64}
    weights, full = fit_folds(
        groups,
        spec["ridge"],
        history=history,
        history_weight=HISTORY_WEIGHT,
        importance=np.array(list(importance.values())),
        target=progress,
    )
    models = [dict(spec, weights=w) for w in weights]
    return measure_policies(groups, models, dict(spec, weights=full))


def read(source, seed, schema):
    """Verify each consolidated archive against its actual training observations."""
    base = source / f"fork-reward-{seed}"
    meta = json.loads(base.with_suffix(".json").read_text(encoding="utf8"))
    if (
        meta["kind"] != "reward"
        or meta["seed"] != seed
        or meta["profile"] not in A0_PRESETS
        or not 1 <= meta["repeats"] <= 8
    ):
        raise ValueError("Wrong reward archive")
    parents = training_runs(source, seed, meta["episodes"], meta["profile"])
    args = SimpleNamespace(kind="reward", seed=seed, shards=1, repeats=meta["repeats"])
    stream = offers(args, schema, parents, 0)
    rows = list(read_matched(stream, source / f"{base.name}-0.jsonl.gz"))
    branches = sum(len(r["choices"]) * len(r["worlds"]) for r in rows)
    if len(rows) != meta["offers"] or branches != meta["branches"]:
        raise ValueError("Archive counts do not match")
    summary = {k: meta[k] for k in ("profile", "seed", "episodes", "offers", "branches")}
    return summary, {int(p["game_seed"]) for p in parents}, rows


def train(source, history_seed, seed, *, objective="progress"):
    if history_seed == seed:
        raise ValueError("History and training seeds must differ")
    schema = Runs(1, 0, character="silent", ascension=0).schema
    old, earlier, history = read(source, history_seed, schema)
    new, current, rows = read(source, seed, schema)
    if earlier & current:
        raise ValueError("Overlapping training parents")
    data = learn(history, rows, objective=objective)
    data.update(
        history=old,
        training=new,
        history_weight=HISTORY_WEIGHT,
        importance=OBJECTIVES[objective][0],
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=OFFER_SCORES)
    p.add_argument("--history-seed", type=seed_value, default=681286)
    p.add_argument("--seed", type=seed_value, default=681289)
    p.add_argument("--objective", choices=OBJECTIVES, default="progress")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = train(args.source, args.history_seed, args.seed, objective=args.objective)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(data["history"], data["training"], data["cross_validation"])


if __name__ == "__main__":
    main()
