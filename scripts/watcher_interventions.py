"""Change one legal action, then return to the original public search until the end."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import replay
from scripts.watcher_misses import losses
from stsbot.a20.review import describe


def one_move(entry, played, index, action):
    """Only the specified move is forced. Check the entire trajectory in the real engine."""
    branch = entry.copy()
    for move in played[:index]:
        if branch.step(move):
            raise ValueError("Intervention after a terminal action")
    obs = {k: v[0] for k, v in branch.observation().items()}
    if not 0 <= action < len(obs["mask"]) or not obs["mask"][action] or action == played[index]:
        raise ValueError("Expected a legal alternative")
    turn = int(obs["scalars"][study.s["turn"]])
    prior = describe(obs, played[index])
    choice = describe(obs, action)
    if branch.step(action):
        tail = []
    else:
        tail, _ = study.play(branch, public=True, later=True)
    moves = [*played[:index], action, *tail]
    win, _ = replay(study.game, entry, moves, "intervention")
    return {
        "step": index + 1,
        "turn": turn,
        "prior": prior,
        "alternative": choice,
        "action": int(action),
        "win": int(win),
        "tail": tail if win else None,
    }


def alternatives(entry, moves):
    episode = entry.copy()
    for i, action in enumerate(moves):
        mask = episode.observation()["mask"][0]
        for other in np.flatnonzero(mask):
            if other != action:
                yield i, int(other)
        if bool(episode.step(action)) != (i + 1 == len(moves)):
            raise ValueError("Incorrect terminal time")


def setup():
    study.setup()
    global cases
    cases = {row["seed"]: row for row in losses(study.game.schema)}


def trial(job):
    seed, batch = job
    case = cases[seed]
    entry = study.entrance(case["source"])
    return [
        {"seed": seed, **one_move(entry, case["played"], index, action)} for index, action in batch
    ]


def jobs():
    for case in losses(study.game.schema):
        entry = study.entrance(case["source"])
        options = list(alternatives(entry, case["played"]))
        for i in range(0, len(options), 6):
            yield case["seed"], options[i : i + 6]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/watcher-lines/interventions.jsonl.gz")
    )
    args = parser.parse_args()
    study.setup()
    inputs = list(jobs())
    expected = sum(len(batch) for _, batch in inputs)
    print("Legal alternatives", expected, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    start = time.perf_counter()
    count = wins = 0
    rescued = set()
    with ProcessPoolExecutor(args.workers, initializer=setup) as pool, gzip.open(tmp, "wt") as f:
        for batch in pool.map(trial, inputs):
            for r in batch:
                count += 1
                if r["win"]:
                    wins += 1
                    rescued.add(r["seed"])
                print(json.dumps(r, separators=(",", ":")), file=f)
            print(count, wins, len(rescued), round(time.perf_counter() - start, 1), flush=True)
    if count != expected:
        raise ValueError("Incomplete enumeration")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
