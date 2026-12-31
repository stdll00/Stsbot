"""Return to the original public policy after each disagreement on a verified winning line."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_coverage import sources
from scripts.watcher_misses import first_difference

STAGES = {
    "bounds": ("trees", "paths"),
    "frontier": ("frontier",),
    "restarts": ("restarts",),
    "closing": ("closing",),
    "hand-value": ("hand-value",),
    "late": ("late",),
    "revisit": ("revisit",),
    "guided": ("guided",),
    "resources": ("resources",),
    "resources-wide": ("resources-wide",),
}


def jobs(stage):
    """Use the first recorded witness for each win added after the initial 108."""
    played = records(DATA / "continued.jsonl.gz") | records(DATA / "repeat.jsonl.gz")
    guides = {}
    for method in STAGES[stage]:
        for seed, row in records(DATA / (method + ".jsonl.gz")).items():
            if row["actions"]:
                if seed in guides or played[seed]["stats"]["continued"]["win"]:
                    raise ValueError("Duplicate witness or prior public victory")
                guides[seed] = method, row["actions"]
    for panel, source in sources():
        seed = source["seed"]
        if seed in guides:
            name, moves = guides.pop(seed)
            yield panel, source, name, moves, played[seed]["continued"]
    if guides:
        raise ValueError("Missing Heart entrance")


def run(job):
    panel, source, name, guide, policy = job
    entry = study.entrance(source)
    state = entry.copy()
    start = 0
    attempts = []
    while True:
        # The first counterfactual reuses the archived loss. Later ones start just
        # after the previous correction, so identical decisions cost no overrides.
        i = start + first_difference(policy, guide[start:])
        for a in guide[start:i]:
            if state.step(a):
                raise ValueError("Premature terminal")
        turn = int(state.observation()["scalars"][0, study.s["turn"]])
        if state.step(guide[i]):
            tail = []
        else:
            tail, _ = study.play(state, public=True, later=True)
        attempts.append({"step": i + 1, "turn": turn, "tail": tail})
        won, _ = replay(study.game, entry, [*guide[: i + 1], *tail], "handoff")
        if won:
            break
        start, policy = i + 1, tail
    return {"seed": source["seed"], "panel": panel, "guide": name, "attempts": attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    args = parser.parse_args()
    dest = args.root / f"handoff-{args.stage}.jsonl.gz"
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".partial")
    cases = list(jobs(args.stage))
    start = time.perf_counter()
    count = 0
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(temp, "wt") as f,
    ):
        for i, row in enumerate(pool.map(run, cases), 1):
            print(json.dumps(row, separators=(",", ":")), file=f)
            count += len(row["attempts"])
            if i % 5 == 0 or i == len(cases):
                f.flush()
                print(i, len(cases), count, round(time.perf_counter() - start, 2), flush=True)
    temp.replace(dest)


if __name__ == "__main__":
    main()
