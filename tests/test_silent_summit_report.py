import gzip
import json

import numpy as np
import pytest

from scripts.silent_credit_eval import ROOT
from scripts.silent_summit import read
from scripts.silent_summit_report import check_fork, check_log, report, verify_runs


def test_compare_from_actual_boss_entrance(tmp_path):
    rows = read(ROOT / "screen/rest_draft-681211-256.jsonl.gz")[:5]

    def save(name):
        path = tmp_path / name
        with gzip.open(path, "wt") as out:
            for row in rows:
                print(json.dumps(row), file=out)
        return path

    control = save("source.jsonl.gz")
    rows[4]["fork"] = 663
    candidate = save("fork.jsonl.gz")
    data = report([control, candidate], 681211, screen=True, fork=50)
    assert data["verified"]
    arm = data["arms"]["fork"]
    assert arm["metrics"]["clear"]["gain"] == 0
    assert list(arm["bosses"]["50"].values()) == [{"arrivals": 1, "wins": 1}]
    with pytest.raises(ValueError, match="Wrong seed"):
        report([control, candidate], 681211)
    rows[4]["fork"] += 1
    with pytest.raises(ValueError, match="prefix"):
        report([control, save("wrong.jsonl.gz")], 681211, screen=True, fork=50)


def test_require_unchanged_prefix_and_nonentrants():
    source = {"index": 0, "floor": 40, "actions": [1, 2, 3]}
    changed = {**source, "actions": [2, 2, 3], "fork": 1}
    with pytest.raises(ValueError, match="prefix"):
        check_fork(changed, source, 33, 1)
    with pytest.raises(ValueError, match="nonentrant"):
        check_fork(changed, source, 50, None)


def test_check_legal_interventions_and_terminal_stats():
    row = read(ROOT / "fast-rest_draft-a0-681221-512.jsonl.gz")[0]
    controls = verify_runs([row])
    assert controls["logged_interventions"]["moves"] == row["changes"]
    with pytest.raises(ValueError, match="terminal"):
        verify_runs([{**row, "hp": row["hp"] + 1}])
    bad = {"index": 0, "actions": [1], "interventions": {"combat": [[0, -1, 1]]}}
    with pytest.raises(ValueError, match="intervention"):
        check_log(bad, np.ones((1, 2), dtype=bool))
