"""At the Act III bosses, vary combat search only. Use the entire development panel."""

import argparse
import csv
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.silent_double import BLOCK, FLOORS, STAGES, observe_boss, play_block
from scripts.silent_forecast import write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import RESULT
from scripts.silent_pairs_fit import DATA, terminal
from scripts.silent_pairs_heart import public_paths
from scripts.verify_silent_forecast import compare
from scripts.verify_silent_pairs import Replay

MODES = ("combined", "paired")
GAMES = 32768
SEED = 918541


def entrances(directory):
    """Share a play only if the recorded decisions agree through the forced map click."""
    game = Replay()
    by_prefix = {}
    for mode, row in public_paths(directory, GAMES, SEED, DATA, 50):
        entry = observe_boss(game.schema, row)
        t = entry[50]["step"]
        key = row["game_seed"], tuple(row["actions"][:t])
        if key in by_prefix:
            parent, _, modes = by_prefix[key]
            if parent["actions"] != row["actions"]:
                raise ValueError("Identical entry with different original combat")
            modes.append(mode)
        else:
            by_prefix[key] = row, entry, [mode]
    return list(by_prefix.values())


def probe(directory):
    sources = entrances(directory)
    print(len(sources), "distinct boss entrances", flush=True)
    for start in range(0, len(sources), BLOCK):
        group = sources[start : start + BLOCK]
        path = directory / "guarded" / f"{start:05d}.jsonl.gz"
        if path.exists():
            results = list(read(path))
        else:
            # Give each job a distinct sort key, even when the same seed arrives
            # with two different decks. Sampling depends on public steps only.
            parents = [dict(r, index=j) for j, (r, _, _) in enumerate(group)]
            results = play_block(parents, [trace for _, trace, _ in group], "guarded")
            write_rows(path, results)
        for j, (source, result) in enumerate(zip(group, results, strict=True)):
            old, trace, modes = source
            t = trace[50]["step"]
            if (
                result["index"] != j
                or result["game_seed"] != old["game_seed"]
                or result["variant"] != "guarded"
                or result["actions"][:t] != old["actions"][:t]
            ):
                raise ValueError("Guarded branch changed its source or pre-boss actions")
            yield {
                "index": old["index"],
                "game_seed": old["game_seed"],
                "modes": modes,
                "entry": trace[50],
                "actions": old["actions"],
                "suffix": result["actions"][t:],
                "before": {k: old[k] for k in RESULT},
                "after": {k: result[k] for k in RESULT},
            }


def summarize(rows, output):
    replay = Replay()
    scores = {
        m + tag: np.zeros((GAMES, len(STAGES)), bool) for m in MODES for tag in ("", "_guarded")
    }
    for r in rows:
        i, t = r["index"], r["entry"]["step"]
        if not 0 <= i < GAMES or str(eval_seed(SEED, i)) != r["game_seed"]:
            raise ValueError("Unexpected development seed")
        parent = dict(r, floor=r["before"]["floor"])
        if observe_boss(replay.schema, parent)[50] != r["entry"] or not r["modes"]:
            raise ValueError("Mismatched boss entrance")
        for tag, ending, actions in (
            ("", r["before"], r["actions"]),
            ("_guarded", r["after"], r["actions"][:t] + r["suffix"]),
        ):
            terminal(ending)
            replay.play(r["game_seed"], actions, ending, offers=False)
            for m in r["modes"]:
                if m not in MODES or scores[m + tag][i, 0] or ending["floor"] < 50:
                    raise ValueError("Missing or duplicate boss entry")
                scores[m + tag][i] = [
                    *(ending["floor"] >= f for f in FLOORS),
                    ending["heart_killed"],
                ]
    # Reconcile each original row with the main report. A loss before floor
    # 50 remains in every paired denominator, even though it needs no replay.
    with gzip.open(output / "milestones.csv.gz", "rt", encoding="utf8") as stream:
        for i, source in zip(range(GAMES), csv.DictReader(stream), strict=True):
            for m in MODES:
                value = source[m]
                stage = 57 if value == "heart_killed" else int(value)
                if int(source["index"]) != i or scores[m][i, [0, 1, 3, 4, 5]].tolist() != [
                    stage >= f for f in (50, 51, 55, 56, 57)
                ]:
                    raise ValueError("Incomplete or different development panel")
    return {
        "seed": SEED,
        "games": GAMES,
        "entrances": len(rows),
        "counts": {m: dict(zip(STAGES, x.sum(0).tolist(), strict=True)) for m, x in scores.items()},
        "paired": {
            f"{a} -> {b}": compare(scores[a], scores[b], STAGES) for a, b in combinations(scores, 2)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Original development trajectories")
    p.add_argument("--output", type=Path, default=DATA / "development")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.check and not args.input:
        p.error("Specify --input or --check")
    path = args.output / "bosses.jsonl.gz"
    dest = args.output / "bosses.json"
    rows = list(read(path) if args.check else probe(args.input))
    summary = summarize(rows, args.output)
    if args.check:
        if summary != json.loads(dest.read_text(encoding="utf8")):
            raise ValueError("Different boss report")
    else:
        write_rows(path, rows)
        dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
