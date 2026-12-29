"""Run the Heart learner from a repository checkout."""

import argparse
from pathlib import Path

import torch

from scripts.model_versions import MODELS
from stsbot.a20 import heart
from stsbot.a20.characters import PROFILES
from stsbot.a20.heart_value import HeartPlayer, ValueModel
from stsbot.a20.teacher import prepare
from stsbot.cli import positive, seed_value

from . import audit, battles, cohorts, controls, release, trials
from .files import digest, read, write


def play(root, character, seed, index):
    path = root / "registry.json"
    active = (
        read(path) if path.is_file() else {"character": character, "round": None, "model": None}
    )
    if active["character"] != character:
        raise ValueError("Wrong character in registry")
    record = active["model"]
    if record:
        if release.approved(root, character, active["cycle"]) != active["round"]:
            raise ValueError("Unverified registry entry")
        if record != release.model(root, active["round"]):
            raise ValueError("Model changed since promotion")
    learned = ValueModel.load(record) if record else None
    heart._init(battles.TEACHER, MODELS[character], character)
    strategy = "survival" if character == "ironclad" else "keys"

    def bind(game):
        return HeartPlayer(game, heart.for_game(game, strategy), learned)

    row = heart._run(seed, index, character, bind)
    heart.replay(row)
    row.update(heart_model=digest(record), round=active["round"])
    target = root / "play" / f"{row['game_seed']}-{digest(record)[:12]}.json"
    write(target, row)
    print(target, row["floor"], row["outcome"], "heart_killed", row["heart_killed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["develop", "run", "play", "verify", "control"])
    parser.add_argument("--reinfer", action="store_true", help="Also recompute every public move")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--character", choices=tuple(PROFILES), default="watcher")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--rounds", type=positive, default=9, help="Development rounds per cycle")
    parser.add_argument("--cycles", type=positive, default=1, help="Cumulative target for run")
    parser.add_argument("--batch", type=positive, default=64, help="Training fights per search")
    parser.add_argument("--workers", type=positive, default=3)
    parser.add_argument("--seed", type=seed_value, default=2026, help="Master for play only")
    parser.add_argument("--index", type=seed_value, default=0, help="Neow index for play only")
    args = parser.parse_args()
    character = args.character
    default = "heart-learning" if character == "watcher" else f"heart-learning-{character}"
    root = args.root or Path("runs") / default
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    with release.single_writer(root):
        if character == "ironclad":
            prepare(battles.TEACHER, character)
        if args.action == "play":
            play(root, character, args.seed, args.index)
            return
        train, dev = cohorts.load(root, character, args.workers, device)
        options = {"rounds": args.rounds, "batch": args.batch, "workers": args.workers}
        if args.action == "verify":
            audit.verify(root, character, train, dev, args.workers, reinfer=args.reinfer)
        elif args.action == "control":
            controls.evaluate(root, character, dev, args.cycles, args.workers)
        elif args.action == "develop":
            trials.run(root / "study", train, dev, character, **options)
        else:
            release.campaign(
                root, character, train, dev, cycles=args.cycles, device=device, **options
            )


if __name__ == "__main__":
    main()
