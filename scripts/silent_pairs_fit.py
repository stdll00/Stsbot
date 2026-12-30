"""Distil exact-seed two-reward comparisons to an optional public-only draft correction."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.silent_forecast import write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import TRAIN, grid, train_parent
from stsbot.a20.silent_pairs import alternative, context, features, group
from stsbot.cli import positive

DATA = Path(__file__).resolve().parents[1] / "experiments" / "silent-pairs"
STAGES = (17, 33, 34, 50, 51, 55, 56)
# One point per floor, eight per milestone and 32 for actually beating the Heart.
# This smooth training target is never used to report a win or promote a policy.
VALUE = (1, *[8] * len(STAGES), 32)
RIDGE = 64
MINIMUM = 32


def terminal(result):
    floor, killed = result["floor"], result["heart_killed"]
    # VictoryRoom after the two Act III bosses is also a VICTORY if a key
    # is missing. This is a real terminal result with no Heart entrance.
    act_three_clear = floor == 52 and result.get("act") == 3 and 0 <= result.get("keys", -1) < 3
    if (
        not 1 <= floor <= 57
        or killed not in (0, 1)
        or result["outcome"] not in ("VICTORY", "DEATH", "TURN_CAP", "STALLED", "DECISION_CAP")
        or (result["outcome"] == "VICTORY") != (bool(killed) or act_three_clear)
        or (floor == 57) != bool(killed)
    ):
        raise ValueError(f"Invalid terminal result at floor {floor}: {result['outcome']}")
    return (floor, *(int(floor >= f) for f in STAGES), killed)


def contrasts(row, *, separate_second=False):
    """One label per decision. Never count the next parent decision again as a suffix."""
    base = terminal(row)
    for j, root in enumerate(row["branches"]):
        if ("second" in root) != ("double" in root):
            raise ValueError("Incomplete second comparison")
        prior, changed = grid(row, j)
        single = terminal(root["single"])
        yield "single", root["first"], base, single
        # The second offer need not exist, or be the same, under both first actions.
        best_prior = max(map(terminal, prior))
        best_changed = max(map(terminal, changed))
        yield "paired", root["first"], best_prior, best_changed
        if "second" in root:
            mode = "second" if separate_second else "paired"
            yield mode, root["second"], single, terminal(root["double"])


def aggregate(rows, *, separate_second=False):
    """Integer sufficient statistics. Include both losses and zero differences."""
    counts = defaultdict(lambda: [0] * (len(VALUE) + 1))
    for row in rows:
        for mode, offer, before, after in contrasts(row, separate_second=separate_second):
            if (
                alternative(offer, offer["prior"]) != offer["other"]
                or min(before[0], after[0]) < offer["floor"]
            ):
                raise ValueError("Invalid comparison")
            key = context(offer, offer["prior"], offer["other"])
            stats = counts[mode, key]
            stats[0] += 1
            for i, (a, b) in enumerate(zip(before, after, strict=True), 1):
                stats[i] += b - a
    return [[mode, list(key), values] for (mode, key), values in sorted(counts.items())]


def fit(stats, mode, margin):
    """Ridge regression of the paired difference on the public take-vs-skip features."""
    samples = [(key, totals) for kind, key, totals in stats if kind == mode]
    if not samples or not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected comparison data and a non-negative margin")
    names = sorted({name for key, _ in samples for name in features(key)})
    columns = {name: i for i, name in enumerate(names)}
    x = np.zeros((len(samples), len(names)))
    sums = np.zeros(len(samples))
    counts = np.zeros(len(samples))
    support = Counter()
    for i, (key, (n, *delta)) in enumerate(samples):
        if n < 1 or len(delta) != len(VALUE) or any(abs(d) > n for d in delta[1:]):
            raise ValueError("Invalid comparison counts")
        support[group(key)] += n
        counts[i] = n
        # Delta is other minus prior. Convert to take minus skip before fitting.
        sums[i] = (-1 if key[2] else 1) * np.dot(delta, VALUE)
        for name, value in features(key).items():
            x[i, columns[name]] = value
    gram = x.T @ (x * counts[:, None])
    weights = np.linalg.solve(gram + RIDGE * np.eye(len(names)), x.T @ sums)
    return {
        "mode": mode,
        "seed": TRAIN,
        "comparisons": sum(support.values()),
        "minimum": MINIMUM,
        "margin": margin,
        "support": dict(sorted(support.items())),
        "weights": {k: round(float(w), 8) for k, w in zip(names, weights, strict=True)},
    }


def training(directory, games):
    i = 0
    for path in sorted(directory.glob("*.jsonl.gz"), key=lambda p: int(p.name.split(".")[0])):
        if path.name != f"{i:05d}.jsonl.gz":
            raise ValueError(f"Missing or out-of-order training shard at {i}")
        for row in read(path):
            yield train_parent(row, i)
            i += 1
    if i != games:
        raise ValueError(f"Expected {games} starts, got {i}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--search", type=Path, help="Create new statistics from complete training shards"
    )
    p.add_argument("--games", type=positive, default=32768)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--check", action="store_true", help="Refit and compare stored policies")
    args = p.parse_args()
    path = args.data / "contrasts.jsonl.gz"
    if args.search:
        stats = aggregate(training(args.search, args.games))
        if args.check:
            if stats != list(read(path)):
                raise ValueError("Statistics differ from training runs")
        else:
            write_rows(path, stats)
    else:
        stats = list(read(path))
    for mode in ("single", "paired"):
        dest = args.data / f"{mode}.json"
        policy = fit(stats, mode, args.margin)
        if args.check:
            if json.loads(dest.read_text(encoding="utf8")) != policy:
                raise ValueError(f"Different policy: {mode}")
        else:
            dest.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf8")
        print(mode, policy["comparisons"], "comparisons")


if __name__ == "__main__":
    main()
