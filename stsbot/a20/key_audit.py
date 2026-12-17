"""Find the first decision the key guard would change in each recorded policy run."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..cli import positive
from . import heart
from .environment import Runs
from .keys import KeyGuard
from .tactics import VERB
from .teacher import prepare


def first_change(record, guard):
    """Reuse the exact action prefix as long as the guard returns the original decision."""
    schema = guard.schema
    actions = np.asarray(record["actions"], dtype=np.int32)
    obs = heart.trace_ironclad(record, schema, ["paths", "potions", "options"])
    s = guard.s
    candidates = (obs["scalars"][:, s["act"]] == 3) & np.isin(
        VERB[actions], ["USE_POTION", "CHOOSE_OPTION", "CONFIRM"]
    )
    for j in np.flatnonzero(candidates):
        change = guard.restrict({k: v[j] for k, v in obs.items()}, actions[j])
        if change:
            return int(j), change[0]
    return None


def resume(record, change):
    step, reason = change
    pos = 0

    def bind(game):
        guarded = heart.for_game(game, "keys")

        def decide(obs, screen):
            nonlocal pos
            pos += 1
            if pos <= step:
                return record["actions"][pos - 1]
            if pos == step + 1 and heart.select(obs, screen) != record["actions"][step]:
                raise ValueError(f"Original decision does not reproduce for {record['index']}")
            return guarded(obs, screen)

        return decide

    result = heart._run(record["seed"], record["index"], "ironclad", bind)
    if result["actions"][step] == record["actions"][step]:
        raise RuntimeError("Expected a new decision")
    heart.replay(result)
    return dict(
        result,
        model_sha256=record["model_sha256"],
        strategy="keys",
        intervention={"reason": reason, "step": step},
    )


def audit_record(record):
    change = first_change(record, KeyGuard(Runs(1, record["seed"]).schema))
    return resume(record, change) if change else None


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("records", nargs="+", type=Path)
    args.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    args.add_argument("--model", type=Path, default=Path("models/a20/transfer.npz"))
    args.add_argument("--output", type=Path, default=Path("runs/a20/key-audit"))
    args.add_argument("--workers", type=positive, default=2)
    opts = args.parse_args()
    records = heart.read_records(opts.records, opts.model, 2026, 10000, 10000, "ironclad")
    if records[0].get("strategy", "none") != "none":
        raise ValueError("Require unassisted records")
    prepare(opts.teacher, "ironclad")
    with ProcessPoolExecutor(
        max_workers=opts.workers,
        initializer=heart._init,
        initargs=(opts.teacher, opts.model, "ironclad"),
    ) as pool:
        changed = list(pool.map(audit_record, records, chunksize=4))
    write_report(records, changed, opts.output)


def write_report(records, changed, output):
    output.mkdir(exist_ok=True, parents=True)
    saved = lost = 0
    with (
        (output / "keys.csv").open("w", newline="") as f,
        (output / "changed.jsonl").open("w") as out,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "index",
                "game_seed",
                "old_heart",
                "new_heart",
                "reason",
                "step",
                "new_floor",
                "new_outcome",
            ]
        )
        for r, trial in zip(records, changed, strict=True):
            d = trial or r
            intervention = d.get("intervention", {})
            if trial:
                print(json.dumps(trial, separators=(",", ":")), file=out)
            saved += r["heart_killed"] < d["heart_killed"]
            lost += r["heart_killed"] > d["heart_killed"]
            writer.writerow(
                [
                    r["index"],
                    r["game_seed"],
                    r["heart_killed"],
                    d["heart_killed"],
                    intervention.get("reason", ""),
                    intervention.get("step", ""),
                    d["floor"],
                    d["outcome"],
                ]
            )
    print(f"{sum(bool(x) for x in changed)} changed, {saved} gained, {lost} lost")


if __name__ == "__main__":
    main()
