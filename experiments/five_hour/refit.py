"""Refit the adaptive planner's fight cost model using each PPO policy's own runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from sts_env import train_seed

from stsbot.a20.apprentice import collect_from
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.forecast_train import dataset, fit
from stsbot.a20.student import Student


def collect(folder, source, episodes, seed):
    torch.set_num_threads(1)
    model = Student.load(source, folder.name)
    collect_from(folder / "games.jsonl", model, "adaptive", episodes, seed, batch=40)


def train(folder, source, episodes, seed):
    char = folder.name
    records = [json.loads(line) for line in (folder / "games.jsonl").read_text().splitlines()]
    if len(records) != episodes or any(
        r["teacher"] != "adaptive" or r["seed"] != int(train_seed(seed, 0, i))
        for i, r in enumerate(records)
    ):
        raise ValueError("Unexpected training seeds or teacher")
    model = Student.load(source, char)
    torch.manual_seed(seed)
    train_set = dataset(records[:-240], char)
    validation = dataset(records[-240:], char)
    with torch.no_grad():
        original = (model.forecast(validation[0]) - validation[1]).abs().mean().item() * 10
    forecast, metrics = fit(train_set, validation, 24, "cuda")
    forecast.scale = model.forecast.scale
    model.forecast = forecast
    model.save(folder / "refit.npz")
    metrics.update(
        character=char,
        seed=seed,
        episodes=episodes,
        source=source.as_posix(),
        holdout=240,
        previous_mae=original,
        scale=forecast.scale,
    )
    (folder / "training.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs=3, type=Path, help="Defect, Watcher and Silent, in order")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = [
        (args.output / c, source, 2520, 860930 + i)
        for i, (c, source) in enumerate(zip(SEARCH_CHARACTERS, args.sources, strict=True))
    ]
    if not args.reuse:
        args.output.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(3) as pool:
            futures = [pool.submit(collect, *job) for job in jobs]
            for f in futures:
                f.result()
    for job in jobs:
        train(*job)
