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

from . import (
    allocation,
    audit,
    battles,
    cohorts,
    controls,
    interventions,
    ledger,
    release,
    summary,
    trials,
)
from .files import digest, read, write


def play(root, character, seed, index):
    path = root / "registry.json"
    active = (
        read(path) if path.is_file() else {"character": character, "round": None, "model": None}
    )
    if active["character"] != character:
        raise ValueError("Wrong character in registry")
    record = active["model"]
    if path.is_file():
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
    parser.add_argument("action", choices=["develop", "run", "play", "verify", "control", "record"])
    parser.add_argument("--reinfer", action="store_true", help="Also recompute every public move")
    parser.add_argument(
        "--freeze", action="store_true", help="Stop run after locking the next candidate"
    )
    parser.add_argument(
        "--with-controls",
        action="store_true",
        help="After each decision also compare against untrained weights and replay training forks",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--character", choices=(*PROFILES, "all"), default="watcher")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument(
        "--rounds",
        type=positive,
        default=9,
        help="Development rounds per cycle (average per character for run --character all)",
    )
    parser.add_argument("--cycles", type=positive, default=1, help="Cumulative target for run")
    parser.add_argument(
        "--empty-windows",
        type=positive,
        default=2,
        help="Stop run after this many development budgets with only reused policies",
    )
    parser.add_argument("--batch", type=positive, help="Training fights per search (default 64)")
    parser.add_argument("--workers", type=positive, default=3)
    parser.add_argument("--seed", type=seed_value, default=2026, help="Master for play only")
    parser.add_argument("--index", type=seed_value, default=0, help="Neow index for play only")
    args = parser.parse_args()
    if args.freeze and args.action != "run":
        parser.error("--freeze applies to run only")
    if args.with_controls and args.action != "run":
        parser.error("--with-controls applies to run only")
    if args.character == "all":
        allocation.run(args, lambda child: execute(child, parser))
    else:
        execute(args, parser)


def execute(args, parser):
    character = args.character
    root = args.root or allocation.default_root(character)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    if character == "ironclad":
        prepare(battles.TEACHER, character)
    if args.action == "verify":
        if not args.root and not (root / "study").exists():
            root = ledger.RECORDS / character
        if (root / "manifest.json").exists():
            ledger.check(root)
        train, dev = cohorts.load(root, character, args.workers, device, readonly=True)
        audit.verify(root, character, train, dev, args.workers, reinfer=args.reinfer)
        if (root / "summary.json").exists() and read(root / "summary.json") != summary.report(root):
            raise ValueError("Different learning summary")
        return
    if root.resolve().is_relative_to(ledger.RECORDS.resolve()):
        parser.error("Work in runs/ and use record to save completed experiments")
    with release.single_writer(root):
        if args.action in ("run", "play", "control") or (
            not args.root and args.action == "develop"
        ):
            ledger.restore(root, character)
        if args.action == "play":
            play(root, character, args.seed, args.index)
            return
        train, dev = cohorts.load(
            root, character, args.workers, device, readonly=args.action in ("control", "record")
        )
        experiment = root / "study/experiment.json"
        batch = args.batch or (read(experiment)["batch"] if experiment.is_file() else 64)
        options = {"rounds": args.rounds, "batch": batch, "workers": args.workers}

        def control(attempt):
            if args.action == "run" and not controls.pending(root, attempt):
                return
            controls.evaluate(root, character, dev, attempt, args.workers)
            folder = root / "cycles" / f"{attempt:03d}"
            frozen = read(folder / "selection.json")
            rows = interventions.evaluate(
                root / "study", train, frozen, folder / "interventions", args.workers
            )
            print("verified training forks", len(rows), flush=True)

        if args.action == "record":
            audit.verify(root, character, train, dev, args.workers, reinfer=args.reinfer)
            with release.single_writer(release.CLAIMS / character / "publication"):
                report = summary.report(root)
                ledger.export(root, character)
                write(ledger.RECORDS / character / "summary.json", report)
        elif args.action == "control":
            control(args.cycles)
        elif args.action == "develop":
            trials.run(root / "study", train, dev, character, device=device, **options)
        else:
            release.campaign(
                root,
                character,
                train,
                dev,
                cycles=args.cycles,
                device=device,
                freeze=args.freeze,
                empty_windows=args.empty_windows,
                after_decision=control if args.with_controls else None,
                **options,
            )
        if (root / "study/rounds/000/result.json").is_file():
            write(root / "summary.json", summary.report(root))


if __name__ == "__main__":
    main()
