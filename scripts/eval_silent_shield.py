"""Continue complete A20H runs from the first public Shield and Spear observation."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts.ascension_replay import replay
from scripts.play_silent_heart import HeartRunner
from scripts.silent_forecast import Run, write_rows
from scripts.silent_shield_starts import COHORTS, ROOT, shield_start, starts
from stsbot.a20.review import restore
from stsbot.cli import positive

DATA = ROOT / "experiments/silent-shield"


@torch.inference_mode()
def continue_run(source, *, shield=True):
    runner = HeartRunner(shield=shield)
    prefix = source["actions"][: source["start"]]
    run = Run(source["index"], int(source["game_seed"]), prefix)
    restore(runner.game, run.snapshot())
    runner.slots[0] = run
    runner.active[0] = runner.real[0] = True
    (row,) = runner.play([])
    row.update(
        seed=source["seed"],
        character="silent",
        cohort=source["cohort"],
        variant="shield" if shield else "control",
        shield_plans=runner.shield_plans,
        heart_plans=runner.plans,
    )
    return row


def check(source, row):
    n = source["start"]
    if (
        source["game_seed"] != row["game_seed"]
        or source["cohort"] != row["cohort"]
        or row["actions"][:n] != source["actions"][:n]
        or row["variant"] != "shield"
    ):
        raise ValueError("Wrong Shield and Spear checkpoint")
    replay(row)
    return shield_start(row, source["source"], source["cohort"])


def worker(job):
    source, cache = job
    path = cache / f"{source['seed']}-{source['index']}.jsonl.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf8") as f:
            (row,) = map(json.loads, f)
    else:
        row = continue_run(source)
    checked = check(source, row)
    if not path.exists():
        write_rows(path, [row])
    print(
        row["cohort"],
        row["index"],
        source["heart_start_hp"],
        checked["heart_start_hp"],
        row["heart_killed"],
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for name in args.cohorts:
            rows = list(pool.map(worker, ((r, args.cache) for r in starts(name))))
            write_rows(DATA / f"{name}.jsonl.gz", rows)


if __name__ == "__main__":
    main()
