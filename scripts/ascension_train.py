"""Matched PPO updates on increasing ascensions or on A20 throughout."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.model_versions import V1_7_MODELS as MODELS
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs
from stsbot.a20.long_train import Trainer, dump, save
from stsbot.cli import positive, seed_value

LADDER = (0, 5, 10, 15, 20)
SCHEDULES = {"ladder": LADDER, "direct": (20,) * len(LADDER)}


def train(output, arm, character, seed, updates_per_stage, envs, horizon, device="cpu"):
    levels = SCHEDULES[arm]
    if not 0 <= seed <= 2**63 - len(levels):
        raise ValueError("Stage seed exceeds the training seed limit")
    source = MODELS[character]
    output.mkdir(parents=True, exist_ok=False)
    job = {
        "arm": arm,
        "levels": levels,
        "character": character,
        "source": source.as_posix(),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": seed,
        "updates_per_stage": updates_per_stage,
        "envs": envs,
        "horizon": horizon,
        "objective": "progress",
        "torch": torch.__version__,
        "device": device,
    }
    dump(output / "job.json", job)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Trainer's warm start expects <dir>/<character>/refined.npz.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / character).mkdir()
        shutil.copyfile(source, root / character / "refined.npz")
        trainer = Trainer(
            character,
            root,
            seed,
            envs,
            1,
            horizon,
            device=device,
            initial=root,
            objective=job["objective"],
        )
    # Use the released encoder, including the Silent's out-of-combat guide.
    trainer.encode = trainer.model.encoder(trainer.games.schema)
    updates = len(levels) * updates_per_stage
    with (
        (output / "progress.jsonl").open("w", encoding="utf8") as progress,
        (output / "stages.jsonl").open("w", encoding="utf8") as stages,
    ):
        for stage, level in enumerate(levels, 1):
            # Match resets, sampling seeds and the global LR schedule across arms.
            # The optimizer and learned policy persist. Unfinished runs are discarded.
            stage_seed = seed + stage - 1
            torch.manual_seed(stage_seed)
            trainer.games = Runs(envs, stage_seed, character=character, ascension=level)
            trainer.floors.clear()
            episodes, hearts = trainer.total, trainer.hearts
            for _ in range(updates_per_stage):
                metrics = trainer.update(trainer.count / (updates - 1))
                row = dict(metrics, stage=stage, ascension=level, stage_seed=stage_seed)
                print(json.dumps(row), file=progress, flush=True)
            path = output / f"stage-{stage}.npz"
            save(trainer.model, path)
            row.update(
                checkpoint=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                stage_episodes=trainer.total - episodes,
                stage_hearts=trainer.hearts - hearts,
            )
            print(json.dumps(row), file=stages, flush=True)
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=SCHEDULES, required=True)
    parser.add_argument("--character", choices=SEARCH_CHARACTERS, default="watcher")
    parser.add_argument("--seed", type=seed_value, default=473411)
    parser.add_argument("--updates-per-stage", type=positive, default=16)
    parser.add_argument("--envs", type=positive, default=64)
    parser.add_argument("--horizon", type=positive, default=48)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
