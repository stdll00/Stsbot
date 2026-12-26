"""Matched evaluations of a fixed checkpoint and PPO checkpoints with key assistance."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from scripts.ascension_train import LADDER, SCHEDULES
from scripts.model_versions import V1_7_MODELS as MODELS
from stsbot.a20.evaluate import play_indices, summarize
from stsbot.a20.long_train import device_batch
from stsbot.a20.student import Student
from stsbot.cli import positive, seed_value


class Policy:
    """Keep the simulator and action indices on CPU even when scoring on a GPU."""

    def __init__(self, path, character, device):
        self.character = character
        self.device = device
        self.model = Student.load(path, character).to(device)
        self.encoder = self.model.encoder

    def __call__(self, x):
        scores, values = self.model(device_batch(x, self.device))
        return scores.cpu(), values.cpu()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def models(root, character, seeds, stage):
    source = MODELS[character]
    yield "base", source
    budget = None
    for seed in seeds:
        for arm, schedule in SCHEDULES.items():
            folder = root / str(seed) / arm
            meta = json.loads((folder / "job.json").read_text())
            params = tuple(
                meta[k]
                for k in ("envs", "horizon", "updates_per_stage", "objective", "device", "torch")
            )
            if budget is None:
                budget = params
            if budget != params or meta["character"] != character or meta["arm"] != arm:
                raise ValueError(f"Inconsistent training budget or model: {folder}")
            if (meta["sha256"], meta["seed"], meta["levels"]) != (
                digest(source),
                seed,
                list(schedule),
            ):
                raise ValueError(f"Inconsistent training job: {folder}")
            stats = (folder / "stages.jsonl").read_text().splitlines()
            row = json.loads(stats[stage - 1])
            path = folder / f"stage-{stage}.npz"
            if (
                row["stage"] != stage
                or row["stage_seed"] != seed + stage - 1
                or row["ascension"] != schedule[stage - 1]
                or row["decisions"] != stage * params[0] * params[1] * params[2]
                or digest(path) != row["sha256"]
            ):
                raise ValueError(f"Inconsistent checkpoint: {path}")
            yield f"{arm}-{seed}", path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/gpu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=seed_value, nargs="*", default=[473411])
    parser.add_argument("--stage", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--levels", type=int, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--character", default="watcher", choices=("watcher", "defect", "silent"))
    parser.add_argument("--eval-seed", type=seed_value, default=473420)
    parser.add_argument("--episodes", type=positive, default=512)
    parser.add_argument("--batch", type=positive, default=256)
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for level in args.levels or [LADDER[args.stage - 1]]:
        for label, path in models(args.root, args.character, args.seeds, args.stage):
            if args.skip_base and label == "base":
                continue
            model = Policy(path, args.character, args.device)
            rows = []
            for start in range(0, args.episodes, args.batch):
                indices = range(start, min(start + args.batch, args.episodes))
                rows.extend(
                    play_indices(model, args.eval_seed, indices, True, "keys", ascension=level)
                )
            output = args.output / f"{args.character}-a{level}-s{args.stage}-{label}.csv"
            fingerprint = digest(path)
            with output.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["model", "sha256", *rows[0]])
                writer.writeheader()
                writer.writerows(dict(model=label, sha256=fingerprint, **row) for row in rows)
            print(output.name, summarize(rows), flush=True)


if __name__ == "__main__":
    main()
