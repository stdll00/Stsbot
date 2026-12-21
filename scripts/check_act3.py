"""Replay every published Act III prefix and all three continuations, including key checks."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sts_env import replay_games

from stsbot.a20.environment import Runs, config_for
from stsbot.a20.keys import KeyGuard

ROOT = Path("experiments/browser-v1.5")


def verify():
    with gzip.open(ROOT / "holdout.csv.gz", "rt") as f:
        rows = {int(row["index"]): row for row in csv.DictReader(f)}
    with gzip.open(ROOT / "holdout.jsonl.gz", "rt") as f:
        traces = list(map(json.loads, f))
    expected = [i for i, r in rows.items() if int(r["prior_floor"]) >= 34]
    assert [trace["index"] for trace in traces] == expected
    replay_traces(rows, traces, 34, ("prior", "deck", "planned"))
    print(len(traces), "matched Act III prefixes and all three continuations verified")


def replay_traces(
    rows,
    traces,
    start,
    variants,
    *,
    entry_tables=(),
    check_entry=None,
    protect_keys=True,
    hero="silent",
):
    """Check shared prefixes and complete tails, optionally evaluating the first observation."""
    schema = Runs(1, 0, character=hero).schema
    guard = KeyGuard(schema)
    floor, hp = (schema.col("scalars", k) for k in ("floor", "hp"))
    keys = [schema.col("scalars", key + "_key") for key in ("ruby", "emerald", "sapphire")]
    victory = schema.code("outcome", "VICTORY")
    failures = []
    for offset in range(0, len(traces), 16):
        batch = traces[offset : offset + 16]
        games = [rows[t["index"]] for t in batch]
        for variant in variants:
            logs = [t["prefix"] + t[variant] for t in batch]
            bounds = np.cumsum([0, *map(len, logs)])
            moves = np.concatenate(logs).astype(np.int32)
            tables = ["scalars", "mask", "paths", "potions", "options"]
            if variant == variants[0]:
                tables.extend(k for k in entry_tables if k not in tables)
            obs = schema.alloc_rows(len(moves), tables=tables)
            result = replay_games(
                config_for(hero),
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
            if check_entry and variant == variants[0]:
                entries = bounds[:-1] + [len(t["prefix"]) for t in batch]
                check_entry(obs, entries, games)
            for j in np.flatnonzero(guard.candidates(obs)) if protect_keys else ():
                change = guard.restrict({k: v[j] for k, v in obs.items()}, moves[j])
                if change is not None:
                    k = np.searchsorted(bounds, j, side="right") - 1
                    failures.append((variant, batch[k]["index"], int(j - bounds[k]), change[0]))
            for i, (trace, row) in enumerate(zip(batch, games, strict=True)):
                states = obs["scalars"][bounds[i] : bounds[i + 1]]
                entry = len(trace["prefix"])
                assert (states[:entry, floor] < start).all() and states[entry, floor] == start
                first_boss = np.flatnonzero(states[:, floor] == 50)
                health = int(states[first_boss[0], hp]) if len(first_boss) else 0
                assert health == int(row[variant + "_hp50"])
                assert states[states[:, floor] >= 53][:, keys].all()
                win = int(result["outcome"][i] == victory)
                assert int(states[:, floor].max()) + win == int(row[variant + "_floor"])
    assert not failures, failures[:30]


if __name__ == "__main__":
    verify()
