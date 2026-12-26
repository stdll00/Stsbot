"""Replay Act II comparisons and recompute the entry estimate on each saved hand."""

import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import vocab_names

from scripts.check_act3 import replay_traces
from scripts.model_versions import CITY_VALUES, check_versions
from scripts.version_stats import ROOT, read_rows
from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.environment import Runs


def logs(split, root=ROOT):
    with gzip.open(root / (split + ".jsonl.gz"), "rt") as f:
        yield from map(json.loads, f)


@torch.inference_mode()
def verify(split, hero="silent"):
    root = ROOT if hero == "silent" else Path("experiments/browser-v1.7")
    rows = {int(r["index"]): r for r in read_rows(split, root)}
    traces = list(logs(split, root))
    # Selection retains all Act IV runs, holdout includes every Act II boss.
    stage = 55 if split == "selection" else 33
    expected = [
        i for i, r in rows.items() if max(int(r["prior_floor"]), int(r["city_floor"])) >= stage
    ]
    assert [trace["index"] for trace in traces] == expected
    manifest = check_versions()
    release = manifest["archive"]["silent"][0] if hero == "silent" else manifest["models"][hero]
    threshold = release["search"]["city"]["threshold"]
    schema = Runs(1, 0, character=hero).schema
    features = TurnFeatures(schema)
    value = TurnValue.load(CITY_VALUES[hero])
    boss = schema.col("scalars", "act_boss_id")
    names = ["", *vocab_names()["encounter"]]

    def check_entry(obs, entries, games):
        # Floor 32 still exposes the upcoming boss ID.
        assert [names[i] for i in obs["scalars"][entries - 1, boss]] == [g["boss"] for g in games]
        estimates = np.asarray([float(g["estimate"]) for g in games])
        actual = value(torch.from_numpy(features(obs, entries))).sigmoid().numpy()[:, 0]
        np.testing.assert_allclose(actual, estimates, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(actual < threshold, estimates < threshold)

    replay_traces(
        rows,
        traces,
        33,
        ("prior", "city"),
        entry_tables=(*features.tables, "relics"),
        check_entry=check_entry,
        hero=hero,
    )
    print(split, len(traces), "boss estimates, shared prefixes and both tails verified")
    if split == "holdout":
        verify_history(rows, {t["index"]: t for t in traces})


def verify_history(comparison, city):
    rows = {int(r["index"]): r for r in read_rows("history")}
    assert comparison.keys() == rows.keys()
    assert all(r["game_seed"] == comparison[i]["game_seed"] for i, r in rows.items())
    expected = [i for i, r in comparison.items() if int(r["prior_floor"]) >= 34]
    traces = list(logs("history"))
    assert [t["index"] for t in traces] == expected
    for t in traces:
        i = t["index"]
        opening = t.pop("opening")
        assert opening == city[i]["prior"][: len(opening)]
        t["prefix"] = city[i]["prefix"] + opening
        rows[i]["v13_hp50"] = rows[i]["v14_hp50"] = t.pop("hp50")
    replay_traces(rows, traces, 34, ("v13", "v14"))
    print(len(traces), "Act III prefixes and v1.3/v1.4 continuations verified")

    records = list(logs("legacy"))
    assert all(t["version"] in (0, 1, 2) for t in records)
    for n in range(3):
        name = f"v1{n}"
        expected = [i for i, r in rows.items() if int(r[name + "_floor"]) >= 33]
        traces = []
        for t in records:
            if t["version"] == n:
                i = t["index"]
                rows[i][name + "_hp50"] = t["hp50"]
                traces.append({"index": i, "prefix": [], name: t["moves"]})
        assert [t["index"] for t in traces] == expected
        replay_traces(rows, traces, 0, (name,), protect_keys=n >= 2)
        print(len(traces), f"runs reaching floor 33 with v1.{n} verified")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for split in ("selection", "holdout"):
        verify(split)
    for name in ("defect", "watcher"):
        verify(name, name)
