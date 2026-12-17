import hashlib
import json

import pytest
from sts_env import eval_seed

from stsbot.a20 import compare


def test_paired_exact_test_and_direction():
    assert compare.mcnemar(0, 0) == compare.mcnemar(3, 3) == 1
    assert compare.mcnemar(0, 6) == compare.mcnemar(6, 0) == 0.03125
    assert compare.mcnemar(1, 9) == 22 / 1024
    rows = [{"student": s, "teacher": t} for s, t in [(1, 1), (0, 0)] + [(0, 1)] * 6]
    text = compare.summary(rows, 2026, 10000)
    assert "Apotheosis の心臓撃破率が有意に高かった" in text
    assert "-75.00 ポイント" in text
    assert "両方勝利 1、両方敗北 1" in text
    paired = [{"student": i % 2, "teacher": 1 - i % 2} for i in range(100)]
    assert "-19.70〜+19.70" in compare.summary(paired, 2026, 10000)


def test_paired_report_requires_complete_matching_inputs(tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"new policy")
    student = hashlib.sha256(model.read_bytes()).hexdigest()
    for i in (11, 10):
        for name, digest in (("student", student), ("teacher", compare.DIGEST)):
            row = {
                "index": i,
                "seed": 1,
                "game_seed": int(eval_seed(1, i)),
                "model_sha256": digest,
                "heart_killed": int(i == 11),
                "last_encounter": "The Heart",
                "floor": 57,
            }
            (tmp_path / f"{name}-{i}.jsonl").write_text(json.dumps(row))
    compare.report(tmp_path, 1, 10, 2, model)
    assert "50.00%" in (tmp_path / "report.md").read_text()
    assert len((tmp_path / "paired.csv").read_text().splitlines()) == 3
    with pytest.raises(ValueError, match="range"):
        compare.report(tmp_path, 1, 10, 3, model)
    path = tmp_path / "teacher-10.jsonl"
    path.write_text(json.dumps(dict(row, game_seed=9)))
    with pytest.raises(ValueError, match="game seed"):
        compare.report(tmp_path, 1, 10, 2, model)
