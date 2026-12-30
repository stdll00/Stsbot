"""Separate the value of looking ahead from that of observing additional offers.

Use held-out training starts only. The recorded tree permits a first correction
and a possible second correction at the very next eligible offer. After that
everyone reverts to the original policy, so these are not live-policy scores.
"""

import argparse
import gzip
import json
from itertools import chain, combinations, groupby
from pathlib import Path

import numpy as np

from scripts.silent_pairs import TRAIN
from scripts.silent_pairs_fit import STAGES, aggregate, fit, training
from scripts.verify_silent_forecast import METRICS, compare
from stsbot.a20.silent_pairs import recommend

GAMES = 32768
FOLDS = 4
SOURCES = {
    "single": ("single",),
    "lookahead": ("paired",),
    "expanded": ("single", "second"),
    "paired": ("paired", "second"),
}


def fold(index):
    # All branches from the same seed must stay together.
    return (index // 4096) % FOLDS


def policies_for(parts, held):
    stats = list(chain.from_iterable(part for i, part in enumerate(parts) if i != held))
    return {
        mode: fit([(mode, k, v) for source, k, v in stats if source in sources], mode, 1.0)
        for mode, sources in SOURCES.items()
    }


def choose(row, policy):
    """Make both decisions from public offers before reading their corresponding ending."""
    for root in row["branches"]:
        first = root["first"]
        if recommend(first, first["prior"], policy) == first["prior"]:
            continue
        second = root.get("second")
        if second and recommend(second, second["prior"], policy) != second["prior"]:
            return root["double"]["floor"], first["step"], 2
        return root["single"]["floor"], first["step"], 1
    return row["floor"], -1, 0


def evaluate(search, output, export_fold=None):
    parts = [[] for _ in range(FOLDS)]
    for i, group in groupby(training(search, GAMES), key=lambda r: fold(r["index"])):
        parts[i].extend(aggregate(group, separate_second=True))
    policies = [policies_for(parts, i) for i in range(FOLDS)]
    if export_fold is not None:
        folder = output / f"fold-{export_fold}"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("single", "paired"):
            policy = policies[export_fold][name]
            (folder / f"{name}.json").write_text(
                json.dumps(policy, indent=2) + "\n", encoding="utf8"
            )
    names = ["combined", *SOURCES]
    floors = np.empty((GAMES, len(names)), dtype=np.int16)
    edits = np.zeros_like(floors)
    lines = [
        ",".join(
            [
                "index",
                "fold",
                *names,
                *[m + "_step" for m in SOURCES],
                *[m + "_edits" for m in SOURCES],
            ]
        )
    ]
    for row in training(search, GAMES):
        i = row["index"]
        test = fold(i)
        decisions = [choose(row, p) for p in policies[test].values()]
        ends, steps, changed = zip(*decisions, strict=True)
        floors[i] = [row["floor"], *ends]
        edits[i, 1:] = changed
        lines.append(",".join(map(str, (i, test, *floors[i], *steps, *changed))))
    # terminal() has checked the equivalence of floor 57 and an A20H kill.
    outcomes = {m: floors[:, j, None] >= np.array([*STAGES, 57]) for j, m in enumerate(names)}
    arms = {}
    for j, m in enumerate(names):
        arms[m] = {
            "training_comparisons": [p[m]["comparisons"] for p in policies] if j else [],
            "changed_games": int((edits[:, j] > 0).sum()),
            "changed_twice": int((edits[:, j] == 2).sum()),
            "counts": dict(zip(METRICS, outcomes[m].sum(0).tolist(), strict=True)),
        }
    report = {
        "train_seed": TRAIN,
        "games": GAMES,
        "folds": FOLDS,
        "arms": arms,
        "paired": {
            f"{a} -> {b}": compare(outcomes[a], outcomes[b]) for a, b in combinations(names, 2)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    csv = ("\n".join(lines) + "\n").encode()
    (output / "ablation.csv.gz").write_bytes(gzip.compress(csv, mtime=0))
    (output / "ablation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return arms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--search", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--export-fold", type=int, choices=range(FOLDS), help="Also export public policies for play"
    )
    args = p.parse_args()
    print(json.dumps(evaluate(args.search, args.output, args.export_fold), indent=2))


if __name__ == "__main__":
    main()
