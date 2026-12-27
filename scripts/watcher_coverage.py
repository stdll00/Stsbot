"""Run public opening-coverage variants on all archived Watcher Heart entrances."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_archive import primary
from scripts.watcher_repeat import archives
from stsbot.a20.heart_beam import CoveredBeam, HeartBeam, SpreadBeam


def sources():
    for name, rows, path in (
        ("primary", primary(), "continued.jsonl.gz"),
        ("repeat", archives(), "repeat.jsonl.gz"),
    ):
        indexed = records(DATA / path)
        for row in rows:
            if row["seed"] in indexed:
                yield name, row
                del indexed[row["seed"]]
        if indexed:
            raise ValueError("Missing archived starts")


def planner(mode):
    if mode in ("spread12", "spread24"):
        return SpreadBeam(study.game, 12 if mode == "spread12" else 24)
    if mode == "continued":
        return HeartBeam(study.game, "deep")
    if mode == "wide":
        beam = HeartBeam(study.game, "deep")
        beam.width *= 2
        beam.carry_width *= 2
        return beam
    if mode not in ("carry", "both"):
        raise ValueError("Unrecognized variant")
    return CoveredBeam(study.game, within_turn=mode == "both")


def compare(job):
    panel, row, mode = job
    ep = study.entrance(row)
    moves, stats = study.play(ep, public=True, later=True, planner=planner(mode))
    replay(study.game, ep, moves, mode, stats)
    return {"seed": row["seed"], "panel": panel, "mode": mode, "moves": moves, "stats": stats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--mode", choices=("carry", "both", "wide", "spread12", "spread24"), required=True
    )
    args = p.parse_args()
    path = study.ROOT / (args.mode + ".jsonl.gz")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    start = time.perf_counter()
    n = wins = 0
    jobs = ((panel, row, args.mode) for panel, row in sources())
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for row in pool.map(compare, jobs):
            print(json.dumps(row, separators=(",", ":")), file=f)
            n += 1
            wins += row["stats"]["win"]
            if n % 24 == 0 or n in (408, 676):
                f.flush()
                print(args.mode, n, wins, round(time.perf_counter() - start, 1), flush=True)
    if n != 676:
        raise ValueError("Incomplete coverage study")
    tmp.replace(path)


if __name__ == "__main__":
    main()
