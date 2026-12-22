import gzip
import json

import numpy as np
import pytest
from sts_env import EVAL_BIT

from scripts import check_supplies as audit
from scripts import seed_audit
from scripts.browser.search import make_search
from scripts.model_versions import check_versions, search_release, supply_release
from scripts.play_browser import metadata, parse_seed
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import SOURCE, VERB


def test_supply_release_is_opt_in_and_keeps_the_heart_policy(tmp_path):
    info = check_versions()
    assert all(supply_release(info, h) is None for h in ("ironclad", "silent", "defect"))
    parent = search_release(info, "watcher")
    selection = audit.read(audit.ROOT / "selection.json")
    settings = audit.read(audit.ROOT / "candidates.json")["arms"][selection["pick"]]
    assert settings.keys() == {"supplies", "reserve"}
    assert supply_release(info, "watcher") == {
        **parent,
        "version": "v1.11",
        "search": {**parent["search"], **settings},
    }
    assert parent["version"] == "v1.10" and settings.keys().isdisjoint(parent["search"])
    assert info["models"]["watcher"]["version"] == "v1.7"
    path = tmp_path / "versions.json"
    info["supplyTrial"]["watcher"]["settings"]["reserve"]["hp"] = 0
    path.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="Invalid Act IV settings"):
        check_versions(path)
    info.pop("supplyTrial")
    path.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="Missing Act IV comparison"):
        check_versions(path)


def test_act_four_rejects_held_out_parents_and_reused_draws(monkeypatch):
    plan = audit.read(audit.ROOT / "plan.json")
    plan["masters"]["draw1"] = audit.read(audit.horizon.ROOT / "plan.json")["masters"]["draw2"]
    with pytest.raises(ValueError, match="previously used"):
        audit.assignments(plan)
    read = seed_audit.read_rows
    row = next(read(audit.ROOT / "training.jsonl.gz"))
    for seed, error in (
        (row["seed"] | EVAL_BIT, "Only training seeds"),
        (19, "Invalid development parent"),
    ):
        rows = [{**row, "seed": seed}]
        monkeypatch.setattr(
            seed_audit,
            "read_rows",
            lambda p, rows=rows: iter(rows) if p.name == "training.jsonl.gz" else read(p),
        )
        with pytest.raises(ValueError, match=error):
            audit.training()


def test_equal_rollouts_avoid_duplicate_and_expensive_purchases():
    game = Runs(1, 1, character="watcher")
    meta, schema = metadata(game), game.schema
    obs = {k: v[0].copy() for k, v in game.observe().items()}
    settings = audit.read(audit.ROOT / "plan.json")["settings"]
    state = obs["scalars"]
    state[schema.col("scalars", "floor")] = 54
    state[schema.col("scalars", "decision_kind")] = schema.code("decision_kind", "SHOP")
    state[schema.col("scalars", "deck_size")] = 25
    card, skip = [
        next(i for i, v in enumerate(VERB) if v == name) for name in ("SELECT_CARD", "SKIP")
    ]
    obs["mask"][:] = 0
    obs["mask"][[card, skip]] = 1
    cards, slot = obs["cards"], SOURCE[card]
    cards[:] = 0
    cards[slot, 0] = 1
    other = slot + 1
    cards[other, schema.col("cards", "loc")] = schema.code("loc", "DECK")
    seeds = []

    def tied(request):
        n = len(request)
        worlds = request[:, 2].reshape(2, -1)
        np.testing.assert_array_equal(worlds[0], worlds[1])
        assert len(set(worlds[0])) == settings["supplies"]["trials"]
        seeds.append(worlds[0].copy())
        tables = [np.zeros((n, *shape), dtype) for _, dtype, shape in meta["tables"]]
        tables.extend([np.zeros((n, len(meta["columns"]["events"])), "<i4"), np.ones(n, "u1")])
        return b"".join(t.tobytes() for t in tables)

    plan = make_search(meta, schema, settings, tied, None, None, "watcher")
    assert plan(obs, card)["action"] == card
    cards[other, 0] = 1
    assert plan(obs, card)["action"] == skip
    cards[other, 0] = 0
    cards[slot, schema.col("cards", "cost")] = 2
    assert plan(obs, card)["action"] == skip
    state[schema.col("scalars", "floor")] = 52
    assert plan(obs, card) is None and len(seeds) == 3


def test_metrics_include_elite_deaths_and_measure_matched_changes():
    pairs = [
        [[0, 0, 0, 0], [1, 14, 0, 0]],
        [[1, 25, 1, 1], [1, 24, 2, 0]],
        [[0, 0, 0, 0], [0, 0, 0, 0]],
    ]
    score = audit.summarize(100, pairs)
    assert score == {
        "count": 100,
        "starts": 3,
        "arrivals": [1, 2],
        "hp": [25, 38],
        "potions": [1, 2],
        "wins": [1, 0],
        "gained": 1,
        "lost": 1,
        "interval": [-1, 14],
    }


def test_act_four_published_totals_and_browser_paths_match_native():
    spec = check_versions()["supplyTrial"]["watcher"]
    assert audit.results() == spec["report"]
    examples = {}
    for example in spec["examples"]:
        code = example["seed"]
        with gzip.open(audit.ROOT.parent / "browser-v1.11" / f"match-{code}.json.gz") as gz:
            pair = json.load(gz)
        seed = int(parse_seed(code))
        assert all(run["hero"] == "watcher" and int(run["seed"]) == seed for run in pair)
        assert [run["version"] for run in pair] == [spec["from"], spec["version"]]
        old, new = [[m["chosen"] for m in run["frames"]] for run in pair]
        fork = next(i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b)
        floor = pair[1]["frames"][fork]["floor"]
        assert 53 <= floor <= 55 and example["fork"] == [fork, floor, pair[1]["hp"]]
        examples[seed] = [old, new]
    for name in ("rows", "history"):
        for row in seed_audit.read_rows(audit.ROOT / f"{name}.jsonl.gz"):
            if int(row["seed"]) in examples:
                assert examples.pop(int(row["seed"])) == row["actions"]
    assert not examples
