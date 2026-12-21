"""Check both continuations of every published Silent boss encounter against the simulator."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sts_env import replay_games

from stsbot.a20.environment import Runs, config_for

ROOT = Path("experiments/browser-v1.4")


def verify(split, schema):
    with gzip.open(ROOT / (split + ".csv.gz"), "rt") as f:
        rows = list(csv.DictReader(f))
    with gzip.open(ROOT / (split + ".jsonl.gz"), "rt") as f:
        traces = list(map(json.loads, f))
    expected = [i for i, r in enumerate(rows) if int(r["prior_floor"]) >= 50]
    assert [trace["index"] for trace in traces] == expected
    floor, hp, deck = [schema.col("scalars", k) for k in ("floor", "hp", "deck_size")]
    victory = schema.code("outcome", "VICTORY")
    for offset in range(0, len(traces), 24):
        batch = traces[offset : offset + 24]
        for variant in ("prior", "planned", "always", "deep"):
            if variant not in batch[0]:
                continue
            games = [rows[trace["index"]] for trace in batch]
            logs = [t["prefix"] + t[variant] for t in batch]
            bounds = np.cumsum([0, *map(len, logs)])
            moves = np.concatenate(logs).astype(np.int32)
            obs = schema.alloc_rows(len(moves), tables=["scalars", "mask"])
            result = replay_games(
                config_for("silent"),
                [int(g["game_seed"]) for g in games],
                moves,
                bounds,
                None,
                obs,
                num_threads=3,
            )
            assert not result["status"].any() and not result["truncated"].any()
            assert result["terminated"].all()
            np.testing.assert_array_equal(result["t"], np.diff(bounds))
            assert obs["mask"][np.arange(len(moves)), moves].all()
            for i, (trace, row) in enumerate(zip(batch, games, strict=True)):
                states = obs["scalars"][bounds[i] : bounds[i + 1]]
                entry = len(trace["prefix"])
                assert states[:entry, floor].max() < 50
                assert states[entry, [floor, hp, deck]].tolist() == [
                    50,
                    int(row["hp50"]),
                    int(row["deck50"]),
                ]
                win = int(result["outcome"][i] == victory)
                assert int(states[:, floor].max()) + win == int(row[variant + "_floor"])
    print(split, len(traces), "matched prefixes and all continuations verified")


if __name__ == "__main__":
    schema = Runs(1, 0, character="silent").schema
    for name in ("selection", "review", "holdout"):
        verify(name, schema)
