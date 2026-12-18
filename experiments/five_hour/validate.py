"""Second development set for choosing the PPO policy and the combat forecaster."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.evaluate import play
from stsbot.a20.student import Student


def shortlist(path, first, last, runs=2):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_group = defaultdict(list)
    for r in rows:
        source = Path(r["path"])
        if not source.stem.startswith("step-"):
            continue
        number = int(source.stem.split("-")[1])
        if first <= number and (not last or number <= last):
            by_group[(r["character"], source.parents[1])].append(r)
    result = []
    for (char, folder), group in sorted(by_group.items()):
        end = last
        if not end:
            report = json.loads((folder / "complete.json").read_text())
            final = Path(report["results"][char]["checkpoint"])
            end = int(final.stem.split("-")[1])
        names = {Path(row["path"]).name for row in group}
        if names != {f"step-{n:03d}.npz" for n in range(first, end + 1)}:
            raise ValueError(f"Incomplete checkpoints for {folder / char}")
        result.append(Path(max(group, key=lambda r: float(r["score"]))["path"]))
    for char in SEARCH_CHARACTERS:
        if sum(p.parent.name == char for p in result) != runs:
            raise ValueError(f"Expected {runs} runs per character")
    return result


def candidate(path, forecast):
    char = path.parent.name
    model = Student.load(path, char)
    if forecast:
        model.forecast = Student.load(forecast / char / "refit.npz", char).forecast
    else:
        # Warm starts can already contain a refitted forecast.
        model.forecast = Student.load(Path("models/a20") / char / "individual.npz", char).forecast
    return model


def batch(task):
    path, forecast, strategy, seed, start = task
    torch.set_num_threads(1)
    model = candidate(path, forecast)
    return play(model, seed, 40, start, strategy != "none", strategy)


def summary(path, forecast, strategy, rows):
    n = len(rows)
    floors = sum(r["floor"] for r in rows)
    act2, act3, act4 = (sum(r["act"] >= a for r in rows) for a in (2, 3, 4))
    hearts = sum(r["heart_killed"] for r in rows)
    return {
        "character": path.parent.name,
        "path": path.as_posix(),
        "forecast": "refit" if forecast else "original",
        "strategy": strategy,
        "seed": rows[0]["seed"],
        "episodes": n,
        "floor": floors / n,
        "act2": act2,
        "act3": act3,
        "act4": act4,
        "hearts": hearts,
        "score": (floors + 10 * act3 + 20 * act4 + 50 * hearts) / n,
    }


def validate(root, first, last, workers, reuse=None, extra=None):
    paths = shortlist((extra or root) / "comparison.csv", first, last, 1 if extra else 2)
    cached = []
    if reuse:
        for line in reuse.read_text().splitlines():
            row = json.loads(line)
            if Path(row["path"]) in paths and row["seed"] == 80384 and row["episodes"] == 320:
                cached.append(row)
    done = {(r["path"], r["strategy"], r["forecast"]) for r in cached}
    tasks = [
        (path, forecast, strategy, 80384, start)
        for strategy, forecast in (("none", None), ("adaptive", None), ("adaptive", root / "refit"))
        for path in paths
        if (path.as_posix(), strategy, "refit" if forecast else "original") not in done
        for start in range(0, 320, 40)
    ]
    end = f"{last:02d}" if last else "end"
    output = (extra or root) / f"validation-{first:02d}-{end}.jsonl"
    with output.open("x") as f, ProcessPoolExecutor(workers) as pool:
        for result in cached:
            print(json.dumps(result), file=f)
        for task, rows in zip(tasks, pool.map(batch, tasks), strict=True):
            path, forecast, strategy, _, start = task
            if start == 0:
                current = []
            current.extend(rows)
            if len(current) == 320:
                result = summary(path, forecast, strategy, current)
                print(json.dumps(result), flush=True)
                print(json.dumps(result), file=f, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument(
        "last", type=int, help="Use 0 to include every checkpoint through completion"
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--reuse", type=Path, help="Reuse unchanged entries from a shorter window")
    parser.add_argument("--extra", type=Path, help="Evaluate a single additional training run")
    validate(**vars(parser.parse_args()))
