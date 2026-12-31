"""Can longer losses help predict real Watcher victories? Training-only diagnostic."""

import argparse
import json
from pathlib import Path

import torch

from scripts.watcher_misses import first_difference

from . import archive, battles, fit, teacher
from .files import digest, read
from .ledger import RECORDS

# Reproduce the comparison when the study has advanced beyond this point.
LAST_ROUND = 20
GRID = (1.0, 0.1)
FRACTION = 0.25


def unresolved(cases, history):
    """Exclude forced deaths and any fight with even one known winning path."""
    solved = {r["seed"] for r in history if r["wins"]}
    lines = {
        seed: list(case["losses"])
        for seed, case in cases.items()
        if not case["wins"] and case["status"] != "death" and seed not in solved
    }
    for row in history:
        if row["seed"] in lines:
            group = lines[row["seed"]]
            group.extend(row["losses"])
            if row.get("public"):
                if row["public"]["stats"]["win"]:
                    raise ValueError("Winning line in a loss-only group")
                group.append(row["public"]["moves"])
    return lines


def differences(entry, seed, paths):
    """Require two more turns. Compare only common turns after the first differing move."""
    lines = [list(line) for line in dict.fromkeys(tuple(p) for p in paths)]
    starts = [teacher.inspect_line(entry, line, False) for line in lines]
    ends = {}
    pairs = []
    for i, longer in enumerate(starts):
        for j, shorter in enumerate(starts):
            if max(longer) < max(shorter) + 2:
                continue
            step = first_difference(lines[i], lines[j])
            for k in (i, j):
                if k not in ends:
                    ends[k] = teacher.inspect_line(entry, lines[k], False, last=True)
            for a, b, turns in (
                (longer, shorter, sorted(longer.keys() & shorter.keys())),
                (ends[i], ends[j], [max(shorter)]),
            ):
                for turn in turns:
                    if turn not in a:
                        continue
                    lhs, x = a[turn]
                    rhs, y = b[turn]
                    if min(lhs, rhs) > step and x is not None and y is not None:
                        delta = x - y
                        if delta.any():
                            pairs.append((turn, delta))
    return fit.encode(({"seed": seed, "end_turns": [max(row) for row in starts]}, pairs))


def compare(rows, losses):
    extra = [r for r in losses if r["pairs"]]
    before = fit.compare_penalties(rows, grid=GRID)
    after = fit.compare_penalties(rows, grid=GRID, supplement=(extra, FRACTION))
    results = {
        "source": digest(rows),
        "actual_fights": before["fights"],
        "actual_pairs": before["pairs"],
        "unsolved": len(losses),
        "loss_only": digest(losses),
        "extended": sum(max(r["end_turns"]) - min(r["end_turns"]) >= 2 for r in losses),
        "aux_fights": len(extra),
        "aux_pairs": sum(len(r["pairs"]) for r in extra),
    }
    for control, trial in zip(before["choices"], after["choices"], strict=True):
        penalty = control.pop("penalty")
        if trial.pop("penalty") != penalty:
            raise ValueError("Different regularization in matched comparisons")
        results[str(penalty)] = {
            "main": control,
            "extra": trial,
            "qualified": fit.improves_folds(control, trial),
        }
    return results


def report(root):
    torch.set_num_threads(1)
    battles.setup("watcher")
    cases = archive.training()
    rounds = root / "study/rounds"
    history = [
        row for i in range(LAST_ROUND + 1) for row in read(rounds / f"{i:03}/teacher.jsonl.gz")
    ]
    endings = read(rounds / f"{LAST_ROUND:03}/endings.jsonl.gz")
    rows = [r for r in history + endings if r["pairs"]]
    losses = []
    for seed, paths in unresolved(cases, history).items():
        entry, _ = battles.battles.entrance(cases[seed]["source"])
        losses.append(differences(entry, seed, paths))
    return compare(rows, losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RECORDS / "watcher")
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2, sort_keys=True))
