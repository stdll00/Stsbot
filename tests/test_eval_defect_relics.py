import gzip
import json
from itertools import islice

import pytest

from scripts import eval_defect_relics as panel


def records(name, n):
    with gzip.open(panel.PANEL / f"{name}20.jsonl.gz", "rt", encoding="utf8") as stream:
        return list(islice(map(json.loads, stream), n))


def test_evaluation_panel_requires_every_start_and_disjoint_seeds(monkeypatch):
    monkeypatch.setattr(panel, "EPISODES", 2)
    rows = records("before", 2)
    panel.check_panel(rows, [])
    with pytest.raises(ValueError, match="evaluation starts"):
        panel.check_panel(rows[:-1], [])
    with pytest.raises(ValueError, match="reused"):
        panel.check_panel(rows, [rows[1]["game_seed"]])
    for wrong in (rows[0], dict(rows[1], model_sha256="other"), dict(rows[1], heart_relics=True)):
        with pytest.raises(ValueError, match="reference start"):
            panel.check_panel([rows[0], wrong], [])


def test_first_changed_start_requires_the_exact_relic_and_replayed_outcome():
    (changed,) = records("changes", 1)
    before = records("before", changed["index"] + 1)
    result = panel.paired_results(before, [changed])
    assert result["games"] == len(before)
    assert result["changed"] == {changed["relic"]: 1}
    assert result["17"]["gain"] == result["17"]["loss"] == 0
    with pytest.raises(ValueError, match="Unmatched"):
        panel.paired_results(before, [dict(changed, heart_relics=False)])
    with pytest.raises(ValueError, match="first changed relic"):
        panel.paired_results(before, [])
    with pytest.raises(ValueError, match="first changed relic"):
        panel.paired_results(before, [dict(changed, relic_step=changed["relic_step"] + 1)])
    with pytest.raises(ValueError, match="Mismatch"):
        panel.paired_results(before, [dict(changed, hp=changed["hp"] + 1)])


def test_compact_only_accepts_complete_paired_runs_with_matching_prefixes():
    (changed,) = records("changes", 1)
    before = records("before", changed["index"] + 1)
    played = before[:-1] + [
        {k: v for k, v in changed.items() if k not in ("heart_relics", "relic", "relic_step")}
    ]
    assert panel.compact(before, played) == [changed]
    with pytest.raises(ValueError, match="shorter"):
        panel.compact(before, played[:-1])
    with pytest.raises(ValueError, match="Unpaired"):
        panel.compact(before, [dict(played[0], seed=0), *played[1:]])
    moves = played[-1]["actions"].copy()
    moves[0] += 1
    with pytest.raises(ValueError, match="Different prefix"):
        panel.compact(before, [*played[:-1], dict(played[-1], actions=moves)])
    with pytest.raises(ValueError, match="outside"):
        panel.compact(before, [dict(played[0], hp=-1), *played[1:]])
