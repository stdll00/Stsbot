"""Change one legal action, then return to the original public search until the end."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_handoff import jobs as handoffs
from scripts.watcher_misses import first_difference, losses
from stsbot.a20.review import describe


def one_move(entry, played, index, action, *, keep_losses=False, saved_tail=None):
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
    done = branch.step(action)
    if saved_tail is not None:
        tail = saved_tail
    elif done:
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
        "tail": tail if win or keep_losses else None,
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


def handoff_cases(root, stage):
    """Reuse the first recorded handoff; all other alternatives require new decisions."""
    saved = records(root / f"handoff-{stage}.jsonl.gz")
    trees = records(DATA / "trees.jsonl.gz")
    for _, source, name, guide, played in handoffs(stage):
        seed = source["seed"]
        row = saved.pop(seed)
        i = first_difference(played, guide)
        first = row["attempts"][0]
        if first["step"] != i + 1 or row["guide"] != name:
            raise ValueError("Mismatched handoff")
        yield {
            "seed": seed,
            "hp": trees[seed]["hp"],
            "source": source,
            "played": played,
            "known": {name: guide},
            "reuse": {(i, guide[i]): first["tail"]},
        }
    if saved:
        raise ValueError("Unknown handoff")


def add_stage_options(parser):
    stage = parser.add_mutually_exclusive_group()
    for name in ("frontier", "guided", "resources", "resources-wide"):
        stage.add_argument(f"--{name}", action="store_const", const=name, dest="stage")


def frontier_cases(root):
    return handoff_cases(root, "frontier")


def setup(selected):
    study.setup()
    global cases
    cases = {row["seed"]: row for row in selected}


def trial(job):
    seed, batch = job
    case = cases[seed]
    entry = study.entrance(case["source"])
    reuse = case.get("reuse", {})
    return [
        {
            "seed": seed,
            **one_move(
                entry,
                case["played"],
                index,
                action,
                keep_losses=bool(reuse),
                saved_tail=reuse.get((index, action)),
            ),
        }
        for index, action in batch
    ]


def jobs(selected):
    for case in selected:
        entry = study.entrance(case["source"])
        options = list(alternatives(entry, case["played"]))
        for i in range(0, len(options), 6):
            yield case["seed"], options[i : i + 6]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    add_stage_options(parser)
    parser.add_argument("--root", type=Path, default=DATA, help="Folder with handoff results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    study.setup()
    selected = list(
        handoff_cases(args.root, args.stage) if args.stage else losses(study.game.schema)
    )
    inputs = list(jobs(selected))
    name = f"{args.stage}-interventions" if args.stage else "interventions"
    path = args.output or study.ROOT / (name + ".jsonl.gz")
    expected = sum(len(batch) for _, batch in inputs)
    print("Legal alternatives", expected, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    start = time.perf_counter()
    count = wins = 0
    rescued = set()
    with (
        ProcessPoolExecutor(args.workers, initializer=setup, initargs=(selected,)) as pool,
        gzip.open(tmp, "wt") as f,
    ):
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
    tmp.replace(path)


if __name__ == "__main__":
    main()
