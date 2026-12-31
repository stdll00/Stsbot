import csv
import json
from pathlib import Path

import pytest
from sts_env import eval_seed

from scripts.silent_upstream import read, summarize, wilson

ROOT = Path("experiments/silent-upstream")


def test_wilson_ends_lie_exactly_z_standard_errors_from_the_rate():
    for bound in wilson(989, 1024):
        error = (bound * (1 - bound) / 1024) ** 0.5
        assert abs(989 / 1024 - bound) == pytest.approx(1.959963984540054 * error)


def test_saved_runs_cover_every_start_and_match_the_counts():
    rows = read(ROOT / "runs.jsonl.gz")
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf8"))
    assert [r["index"] for r in rows] == list(range(1024))
    assert all(r["seed"] == int(eval_seed(summary["master"], r["index"])) for r in rows)
    assert all((r["outcome"] == "VICTORY") == bool(r["heart_killed"]) for r in rows)
    assert {k: summary[k] for k in summarize(rows)} == summarize(rows)
    with (ROOT / "runs.csv").open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    assert [int(r["heart_killed"]) for r in table] == [r["heart_killed"] for r in rows]
