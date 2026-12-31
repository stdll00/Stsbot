"""Test action ranking on held-out training fights without any development or release games."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from stsbot.a20.heart_value import SCALARS, components

from . import archive, battles, fit, teacher
from .files import digest, read
from .ledger import RECORDS

# In SCALARS order. Normalize a typical one-action difference before regularization.
UNITS = np.array([10, 10, 30, 12, 12, 1, 2, 1, 1, 1, 30, 12, 2, 12, 3, 1], dtype=np.float64)
WORLDS = 5


def consequences(state, prior, alternative, turn):
    """Use the same synthetic draws for both actions. Never step the recorded future."""
    scores = []
    for sample in range(WORLDS):
        world = state.copy()
        world.determinize(67123 + turn * 7919 + sample * 202433)
        values = []
        for action in (prior, alternative):
            child = world.copy()
            done = child.step(action)
            obs = child.observation()
            if done or obs["scalars"][0, 31]:
                values.append(None)
            else:
                values.append(components(obs)[0][0] / UNITS)
        # No terminal rewards or comparison against an incomplete observation.
        scores.append(
            np.zeros(len(UNITS)) if any(v is None for v in values) else values[1] - values[0]
        )
    mean = np.mean(scores, axis=0)
    return {f"next/{k}": float(v) for k, v in zip(SCALARS, mean, strict=True) if v}


def examples(rounds, cases, index, exclude=()):
    folder = rounds / f"{index:03d}"
    rows = [r for i in range(index + 1) for r in read(rounds / f"{i:03d}/teacher.jsonl.gz")]
    jobs = teacher.action_jobs(cases, rows, read(folder / "proposal.json"))
    result = []
    for job, saved in zip(jobs, read(folder / "actions.jsonl.gz"), strict=True):
        seed = job[0]["seed"]
        if seed in exclude or not saved["pairs"]:
            continue
        pairs = []
        for (label, state, delta), old in zip(
            teacher.action_examples(job), saved["pairs"], strict=True
        ):
            turn = label["turn"]
            if saved["seed"] != seed or old != [turn, delta]:
                raise ValueError("Different public action contrast")
            after = consequences(state, *label["actions"], turn)
            pairs.append((turn, delta, after))
        result.append({"seed": seed, "pairs": pairs})
    return result


def project(rows, mode):
    result = []
    for row in rows:
        pairs = []
        for turn, action, after in row["pairs"]:
            delta = {"action": action, "next": after, "both": {**action, **after}}[mode]
            pairs.append([turn, delta])
        result.append({"seed": row["seed"], "pairs": pairs})
    return result


def assess(target, other, *, include_target):
    """Keep all variants together, and give each held-out fight exactly one vote."""
    split = fit.partitions(r["seed"] for r in target)
    if len(split) < 5 or any(r["seed"] in split for r in other):
        raise ValueError("Expected five folds and disjoint supplemental training fights")
    losses, total, strict, ties = [], [], [], []
    # When the entire fit is disjoint from the target, use it for all folds.
    if not include_target:
        weights, _ = fit.fit_actions(other, None, 1, None)
    for i in range(5):
        if include_target:
            train = [r for r in target if split[r["seed"]] != i]
            weights, _ = fit.fit_actions(train + other, None, 1, None)
        held = defaultdict(list)
        for row in target:
            if split[row["seed"]] == i:
                for _, delta in row["pairs"]:
                    gap = sum(weights.get(k, 0) * v for k, v in delta.items())
                    held[row["seed"]].append(gap)
        scores = []
        for gaps in held.values():
            values = np.asarray(gaps)
            scores.append(np.logaddexp(0, -values).mean())
            strict.append((values > 0).mean())
            ties.append((values == 0).mean())
        losses.append(round(float(np.mean(scores)), 6))
        total.extend(scores)
    return {
        "loss": round(float(np.mean(total)), 6),
        "strict": round(float(np.mean(strict)), 6),
        "ties": round(float(np.mean(ties)), 6),
        "accuracy": round(float(np.mean(strict) + 0.5 * np.mean(ties)), 6),
        "fold_losses": losses,
    }


def compare(verified, other):
    result = {}
    for name, rows in (("verified", verified), ("other", other)):
        result[name] = {
            "fights": len({r["seed"] for r in rows}),
            "pairs": sum(len(r["pairs"]) for r in rows),
            "source": digest(rows),
        }
    result["simulated_steps"] = (
        2 * WORLDS * (result["verified"]["pairs"] + result["other"]["pairs"])
    )
    for mode in ("action", "next", "both"):
        primary, extra = project(verified, mode), project(other, mode)
        result[mode] = {
            "verified": assess(primary, [], include_target=True),
            "other": assess(primary, extra, include_target=False),
            "combined": assess(primary, extra, include_target=True),
            "other_folds": assess(extra, [], include_target=True),
        }
    before, after = (result[key]["other_folds"] for key in ("action", "next"))
    result["consistent_gain"] = fit.improves_folds(before, after)
    return result


def report(root):
    torch.set_num_threads(1)
    battles.setup("watcher")
    rounds = root / "study/rounds"
    cases = archive.training()
    verified = examples(rounds, cases, 21)
    other = examples(rounds, cases, 7, {r["seed"] for r in verified})
    return compare(verified, other)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RECORDS / "watcher")
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2, sort_keys=True))
