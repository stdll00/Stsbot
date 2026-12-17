"""Switch on the experimental rescue policy at the start of the Heart fight."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ..cli import positive
from . import heart
from .environment import Runs
from .rescue import DEFEND, END, SHRUG, Rescue
from .review import MODEL, SOURCE
from .tactics import VERB
from .teacher import prepare


def trial(record, *, search=True):
    """Keep the original run through Shield and Spear. Never use the death turn."""
    original = record["actions"]
    changes = []

    def bind(game):
        s = game.schema
        floor = s.col("scalars", "floor")
        pos = 0

        def baseline(obs, screen):
            if not changes:
                return original[pos]
            return heart.select(obs, screen)

        guard = Rescue(game, baseline, search=search)

        def play(obs, screen):
            nonlocal pos
            if obs["scalars"][floor] < 56:
                a = original[pos]
            else:
                a = guard(obs, screen)
                if not changes and a != original[pos]:
                    if heart.select(obs, screen) != original[pos]:
                        raise ValueError(f"Baseline disagrees at index {record['index']}")
                    changes.append(pos)
            pos += 1
            return a

        return play

    result = heart._run(record["seed"], record["index"], "ironclad", bind)
    heart.replay(result)
    return dict(
        result,
        strategy="intervention",
        model_sha256=record["model_sha256"],
        intervention={
            "method": "rescue_at_heart" if search else "defense_at_heart",
            "step": changes[0] if changes else None,
        },
    )


def defensive_trial(record):
    """Avoid rerunning an unchanged policy. The prefilter is a superset of both triggers."""
    if record["last_encounter"] != "The Heart":
        return None
    schema = Runs(1, record["seed"]).schema
    obs = heart.trace_ironclad(record, schema, ["cards"])
    state = obs["scalars"]

    def col(k):
        return state[:, schema.col("scalars", k)]

    actions = np.asarray(record["actions"])
    hands = obs["cards"][:, :10, 0]
    defend = (actions == END) & (col("incoming_max") > col("block")) & (hands == DEFEND).any(1)
    draw = (col("hp") <= 10) & (VERB[actions] == "PLAY") & (hands == SHRUG).any(1)
    if not ((col("floor") == 56) & (defend | draw)).any():
        return None
    result = trial(record, search=False)
    if result["intervention"]["step"] is None:
        return None
    return dict(result, strategy="defend")


def baseline(paths):
    """Reconstruct the 10,000 key-guard runs from the original and changed action logs."""
    rows = heart.read_records(paths, MODEL, 2026, 10000, 10000, "ironclad")
    if rows[0].get("strategy", "none") != "none":
        raise ValueError("Expected unassisted transfer runs")
    replacements = heart.read_records(
        [SOURCE.with_name("changed.jsonl")], MODEL, 2026, character="ironclad"
    )
    for d in replacements:
        k = d["index"] - 10000
        j = d["intervention"]["step"]
        if (
            not 0 <= k < len(rows)
            or d["strategy"] != "keys"
            or rows[k]["actions"][:j] != d["actions"][:j]
        ):
            raise ValueError("Mismatched key-guard record")
        rows[k] = d
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument("--workers", type=positive, default=2)
    parser.add_argument("--output", type=Path, default=Path("runs/a20/heart-trial"))
    parser.add_argument(
        "--no-search", action="store_true", help="test only the Defend and Regret rules"
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        nargs="+",
        help="test defend against keys on all 10,000 archived unassisted runs",
    )
    args = parser.parse_args()
    if args.sweep:
        records = baseline(args.sweep)
        run = defensive_trial
    else:
        run = partial(trial, search=not args.no_search)
        records = [
            r
            for r in heart.read_records(
                [SOURCE, SOURCE.with_name("controls.jsonl.gz")], MODEL, 2026, character="ironclad"
            )
            if r["last_encounter"] == "The Heart"
        ]
    prepare(args.teacher, "ironclad")
    args.output.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=heart._init,
            initargs=(args.teacher, MODEL, "ironclad"),
        ) as pool,
        (args.output / "trial.csv").open("w", newline="") as f,
        (args.output / "trial.jsonl").open("w") as out,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "index",
                "original",
                "defend" if args.sweep or args.no_search else "rescue",
                "first_change",
                "hp",
                "outcome",
            ]
        )
        for r, d in zip(records, pool.map(run, records), strict=True):
            step = d["intervention"]["step"] if d else None
            d = d or r
            writer.writerow(
                [r["index"], r["heart_killed"], d["heart_killed"], step, d["hp"], d["outcome"]]
            )
            if step is not None:
                print(json.dumps(d, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main()
