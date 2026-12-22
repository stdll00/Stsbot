import gzip
import json
from pathlib import Path

import pytest
from sts_env import EVAL_BIT

from scripts import check_double as audit
from scripts import seed_audit
from scripts.model_versions import check_versions, combined_release, double_release
from scripts.play_browser import parse_seed
from scripts.train_double import REPEATS, parents


def test_training_splits_are_exclusive_and_models_are_frozen(tmp_path):
    for hero, repeats in REPEATS.items():
        folder = audit.ROOT / hero
        _, rows = parents(folder)
        fit = audit.parent_checks(hero)
        assert fit["worlds"] == len(rows) * repeats
        assert len({r["seed"] for r in rows}) == len(rows)
        assert not any(r["seed"] & EVAL_BIT for r in rows)
        (tmp_path / "plan.json").write_bytes((folder / "plan.json").read_bytes())
        # A replay sampled twice must not leak into a different split.
        for changes in ({"fold": "bogus"}, {"seed": rows[0]["seed"] | EVAL_BIT}, {}):
            with gzip.open(tmp_path / "previous.jsonl.gz", "wt") as f:
                print(json.dumps(rows[0]), file=f)
                print(json.dumps({**rows[0], **changes}), file=f)
            with pytest.raises(ValueError, match="misassigned"):
                parents(tmp_path)


def test_earlier_or_duplicated_panels_cannot_be_drawn_again(monkeypatch):
    plan = audit.read_json(audit.ROOT / "draws.json")
    previous = next(iter(plan["previous_draws"].values()))
    for master in (previous, plan["masters"]["draw1"]):
        plan["masters"]["draw2"] = master
        with pytest.raises(ValueError, match="previously used"):
            audit.assignments(plan)
    draws = iter((previous, plan["masters"]["draw1"], 2**61 + 100))
    monkeypatch.setattr(seed_audit.secrets, "randbits", lambda _: next(draws) - 2**61)
    assert seed_audit.draw_master() == 2**61 + 100


def test_trial_changes_only_two_policies_and_matches_the_selected_budget(tmp_path):
    info = check_versions()
    assert audit.recompute() == audit.read_json(audit.ROOT / "selection.json")
    assert all(double_release(info, h) is None for h in ("ironclad", "silent"))
    for h, cfg in audit.recompute()["picks"].items():
        old, new = info["models"][h], double_release(info, h)
        assert old["version"] == "v1.7" and new["version"] == "v1.9"
        assert old["sha256"] == new["sha256"]
        assert "double" not in old["search"]
        assert new["search"] == {**old["search"], "double": cfg}
        combined = combined_release(info, h)
        assert combined["search"] == {**new["search"], "final": info["trial"][h]["final"]}
        assert combined["version"] == "v1.9.1" and "final" not in new["search"]
    bad = tmp_path / "bad.json"
    info["doubleBoss"]["defect"]["config"]["sha256"] = "0" * 64
    bad.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="Invalid double boss model"):
        check_versions(bad)


@pytest.mark.parametrize(
    "key_name,versions,sources",
    [
        ("doubleBoss", ["v1.7", "v1.9"], ("dev-1", "rows")),
        ("combinedTrial", ["v1.9", "v1.9.1"], ("combined",)),
    ],
)
def test_every_recorded_example_appears_in_the_matching_panel(key_name, versions, sources):
    root = Path("experiments") / ("browser-" + versions[1])
    examples = {}
    for hero, spec in check_versions()[key_name].items():
        for example in spec["examples"]:
            code = example["seed"]
            with gzip.open(root / f"match-{code}.json.gz") as f:
                pair = json.load(f)
            assert [r["version"] for r in pair] == versions
            key = hero, parse_seed(code)
            assert all(r["hero"] == hero and int(r["seed"]) == key[1] for r in pair)
            examples[key] = [[m["chosen"] for m in r["frames"]] for r in pair]
    for source in sources:
        for r in seed_audit.read_rows(audit.ROOT / f"{source}.jsonl.gz"):
            key = r["hero"], int(r["seed"])
            if key in examples:
                assert examples.pop(key) == r["actions"]
    assert not examples


def test_all_draws_are_included_and_controls_are_counted_once():
    report = audit.validate()
    assert {d["hero"]: d["count"] for d in report} == {
        "ironclad": 48,
        "silent": 6144,
        "defect": 6144,
        "watcher": 6144,
    }
    for d in report:
        assert len(d["versions"]) == (2 if d["hero"] in audit.HEROES else 1)
        for stage in d["stages"]:
            assert len(stage["draws"]) == 3
            assert list(map(sum, zip(*stage["draws"], strict=True))) == [
                r[0] for r in stage["rows"]
            ]
        first = next(s for s in d["stages"] if s["floor"] == 50)
        assert all(r[1:] == [0, 0] for r in first["rows"])
    extra = audit.combined()
    assert len(extra) == sum(
        s["rows"][1][0]
        for d in report
        if d["hero"] in audit.HEROES
        for s in d["stages"]
        if s["floor"] == 55
    )


def test_confirmation_is_independent_and_both_versions_start_act_four_together():
    plan = audit.read_json(audit.ROOT / "draws.json")
    followup = audit.read_json(audit.ROOT / "confirm.json")
    followup["masters"]["confirm"] = plan["masters"]["draw3"]
    with pytest.raises(ValueError, match="previously used"):
        audit.assignments(plan, followup)
    info = check_versions()
    for trial in info["combinedTrial"].values():
        data = trial["confirmation"]
        assert data["starts"] == 2048
        assert data["starts"] >= data["act4"] >= max(data["arrivals"])
        assert all(a >= w for a, w in zip(data["arrivals"], data["wins"], strict=True))
    info["trial"]["watcher"]["final"]["turns"] += 1
    with pytest.raises(ValueError, match="settings were changed"):
        audit.confirmation_summary(info)
