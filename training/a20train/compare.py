"""Compare whole runs on the same seeds: the funnel by floor and paired gained/lost runs.

    python -m a20train.compare before.jsonl after.jsonl [more.jsonl ...]

Files are written by common.dump. Every later file is compared with the first one. Intervals are exact
(Clopper-Pearson, 95%); p is the exact two-sided sign test on the runs where only one file got there.
"""

import argparse
import json
from math import comb, exp, lgamma, log
from pathlib import Path

from .common import GOALS

FIELDS = (
    "index",
    "game_seed",
    "act",
    "floor",
    "hp",
    "heart_killed",
    "decisions",
    "keys",
    "outcome",
)
STAGES = [(k, f"{f}F") for k, f in GOALS.items()] + [("hearts", "heart")]


def reached(row, stage):
    return bool(row["heart_killed"]) if stage == "hearts" else row["floor"] >= GOALS[stage]


def tail(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), 0 < p < 1."""
    top = lgamma(n + 1)
    logs = [
        top - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p)
        for i in range(k + 1)
    ]
    return min(1.0, sum(exp(x) for x in logs))


def interval(k, n, level=0.95):
    if not n:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"{k} of {n}")
    cut = (1 - level) / 2

    def solve(count, target):
        """The p at which P(X <= count) = target. The tail falls as p grows."""
        low, high = 0.0, 1.0
        for _ in range(60):
            p = (low + high) / 2
            low, high = (p, high) if tail(count, n, p) > target else (low, p)
        return (low + high) / 2

    return (solve(k - 1, 1 - cut) if k else 0.0), (solve(k, cut) if k < n else 1.0)


def sign_test(gained, lost):
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)


def read(path):
    rows = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            raise SystemExit(
                f"{path}:{number}: not JSON (is the file still being written?)"
            ) from None
        missing = [k for k in FIELDS if k not in r]
        if missing:
            raise SystemExit(f"{path}:{number}: missing {', '.join(missing)}")
        if r["index"] in rows:
            raise SystemExit(f"{path}:{number}: index {r['index']} appears twice")
        rows[r["index"]] = r
    if not rows:
        raise SystemExit(f"{path}: no runs")
    return rows


def check(first, other, names):
    """The same indices with the same game seeds, or nothing is compared."""
    a, b = first.keys(), other.keys()
    if a != b:
        raise SystemExit(
            f"Refused: {names[0]} and {names[1]} hold different runs "
            f"({len(a - b)} only in the first, {len(b - a)} only in the second)"
        )
    differ = [i for i in sorted(a) if str(first[i]["game_seed"]) != str(other[i]["game_seed"])]
    if differ:
        raise SystemExit(
            f"Refused: {names[0]} and {names[1]} differ in the game seed of {len(differ)} of {len(a)} runs, "
            f"first at index {differ[0]}"
        )


def funnel(rows):
    out, before = [], len(rows)
    for stage, label in STAGES:
        k = sum(reached(r, stage) for r in rows.values())
        out.append((label, k, len(rows), interval(k, len(rows)), before))
        before = k
    return out


def paired(first, other):
    out = []
    for stage, label in STAGES:
        gained = sum(reached(other[i], stage) and not reached(first[i], stage) for i in first)
        lost = sum(reached(first[i], stage) and not reached(other[i], stage) for i in first)
        out.append((label, gained, lost, sign_test(gained, lost)))
    return out


def percent(x):
    return f"{100 * x:.2f}%"


def report(files):
    names = [name for name, _ in files]
    for name, rows in files[1:]:
        check(files[0][1], rows, (names[0], name))
    lines = []
    for name, rows in files:
        mean = sum(r["floor"] for r in rows.values()) / len(rows)
        lines += [
            f"{name}: {len(rows)} runs, mean floor {mean:.2f}",
            f"  {'reached':<8}{'runs':>7}{'rate':>9}   {'95% interval':<18}{'of the stage before':>20}",
        ]
        for label, k, n, (low, high), before in funnel(rows):
            step = percent(k / before) if before else "-"
            lines.append(
                f"  {label:<8}{k:>7}{percent(k / n):>9}   {percent(low) + ' - ' + percent(high):<18}{step:>20}"
            )
        lines.append("")
    first = files[0][1]
    for name, rows in files[1:]:
        lines += [
            f"{name} against {names[0]}, same {len(first)} seeds",
            f"  {'reached':<8}{'before':>8}{'after':>8}{'gained':>8}{'lost':>8}{'p':>10}",
        ]
        for label, gained, lost, p in paired(first, rows):
            stage = next(s for s, x in STAGES if x == label)
            before = sum(reached(r, stage) for r in first.values())
            lines.append(
                f"  {label:<8}{before:>8}{before + gained - lost:>8}{gained:>8}{lost:>8}{p:>10.3g}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("files", type=Path, nargs="+", help="run records written by common.dump")
    a = p.parse_args()
    names = [f.stem for f in a.files]
    if len(set(names)) < len(names):
        names = [str(f) for f in a.files]
    print(report([(name, read(path)) for name, path in zip(names, a.files)]))


if __name__ == "__main__":
    main()
