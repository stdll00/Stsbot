"""Full-run A20H command line entry point."""

import argparse
import os
from pathlib import Path

from ..cli import positive, seed_value
from .characters import DEFAULT, PROFILES, SEARCH_CHARACTERS


def main():
    cli = argparse.ArgumentParser(prog="python -m stsbot.a20", description="A20 Heart runs")
    commands = cli.add_subparsers(dest="command", required=True)
    teacher = commands.add_parser("collect", help="download pinned pi3c10 and record teacher runs")
    bc = commands.add_parser("imitate", help="distil greedy actions and soft targets")
    transfer = commands.add_parser("transfer", help="train a fresh policy on the frozen encoder")
    transfer.add_argument("--epochs", type=positive, default=16)
    transfer.add_argument("--output", type=Path)
    heart = commands.add_parser("heart", help="play a policy and record actions")
    heart.add_argument("model", type=Path, nargs="?")
    heart.add_argument("--output", type=Path)
    heart.add_argument("--episodes", type=positive, default=1)
    heart.add_argument(
        "--strategy",
        choices=(
            "none",
            "basic",
            "rules",
            "search",
            "expedition",
            "specialist",
            "ascent",
            "adaptive",
            "defect-act1",
            "deep",
            "keys",
            "rescue",
            "defend",
            "survival",
        ),
        help="defaults to survival for Ironclad and adaptive for other characters",
    )
    replay = commands.add_parser(
        "replay", help="verify action records in the engine without a network"
    )
    replay.add_argument("records", type=Path, nargs="+")
    replay.add_argument("--model", type=Path, help="check the recorded model SHA-256")
    replay.add_argument("--episodes", type=positive, help="require the complete index range")
    replay.add_argument("--csv", type=Path)
    for cmd in (teacher, transfer, heart):
        cmd.add_argument("--teacher", type=Path, help="Apotheosis cache")
        cmd.add_argument("--workers", type=positive, default=3)
    for cmd in (teacher, bc, transfer):
        cmd.add_argument("--data", type=Path)
        cmd.add_argument("--episodes", type=positive, default=52)
    for cmd in (bc, transfer):
        cmd.add_argument("--holdout", type=positive, default=4)
    bc.add_argument("--epochs", type=positive, default=24)
    bc.add_argument("--output", type=Path)
    ppo = commands.add_parser("tune", help="train a small policy with PPO")
    ppo.add_argument("--from-scratch", action="store_true", help="start without imitation weights")
    ppo.add_argument("model", type=Path, nargs="?")
    ppo.add_argument("--updates", type=positive, default=192)
    ppo.add_argument("--envs", type=positive, default=128)
    ppo.add_argument("--horizon", type=positive, default=32)
    ppo.add_argument("--output", type=Path)
    test = commands.add_parser("eval", help="score student checkpoints on the same A20H seeds")
    test.add_argument("models", nargs="+", type=Path)
    test.add_argument("--episodes", type=positive, default=100)
    test.add_argument("--batch-size", type=positive, default=100, help="runs per inference batch")
    for cmd in (test, heart, replay):
        cmd.add_argument("--start", type=seed_value, default=0)
    test.add_argument("--csv", type=Path)
    test.add_argument(
        "--strategy",
        choices=(
            "auto",
            "keys",
            "none",
            "basic",
            "rules",
            "search",
            "expedition",
            "specialist",
            "ascent",
            "adaptive",
            "defect-act1",
            "deep",
        ),
        default="auto",
    )
    train_search = commands.add_parser(
        "search-train", help="collect turn search examples, imitate and fine-tune with PPO"
    )
    train_search.add_argument("--character", choices=SEARCH_CHARACTERS, required=True)
    train_search.add_argument("--output", type=Path)
    train_search.add_argument(
        "--specialist", action="store_true", help="distil the character-specific strategy"
    )
    train_search.add_argument("--episodes", type=positive, default=512)
    train_search.add_argument("--holdout", type=positive, default=32)
    train_search.add_argument("--epochs", type=positive, default=16)
    train_search.add_argument("--updates", type=positive, default=64)
    train_search.add_argument("--seed", type=seed_value, default=6719)
    train_search.add_argument(
        "--reuse", action="store_true", help="train from existing games.jsonl"
    )
    test.add_argument("--no-assist", action="store_true", help="disable all action overrides")
    for cmd, seed in (
        (teacher, 731),
        (bc, 42),
        (ppo, 107),
        (test, 2026),
        (transfer, 777),
        (heart, 2026),
        (replay, None),
    ):
        cmd.add_argument("--seed", type=seed_value, default=seed)
        cmd.add_argument(
            "--character", choices=PROFILES, default=None if cmd is replay else DEFAULT
        )
    discovery = commands.add_parser("discover", help="find and test turn-opening card preferences")
    discovery.add_argument("records", type=Path, nargs="+")
    discovery.add_argument("--model", type=Path, help="compare both orders using this checkpoint")
    discovery.add_argument("--output", type=Path)
    discovery.add_argument("--min-runs", type=positive, default=8)
    discovery.add_argument("--limit", type=positive, default=16)
    discovery.add_argument("--include-starters", action="store_true")
    discovery.add_argument("--workers", type=positive, default=3)
    discovery.add_argument("--teacher", type=Path)
    confirm = commands.add_parser("confirm", help="test a specific opening on fresh seeds")
    confirm.add_argument("first", help="first card ID, optionally ending in +")
    confirm.add_argument("other", help="second card ID")
    confirm.add_argument("--act", choices=range(1, 5), type=int, default=1)
    confirm.add_argument("--episodes", type=positive, default=200)
    confirm.add_argument("--start", type=seed_value, default=100)
    confirm.add_argument("--seed", type=seed_value, default=2026)
    confirm.add_argument("--model", type=Path)
    confirm.add_argument("--output", type=Path)
    confirm.add_argument("--workers", type=positive, default=3)
    confirm.add_argument("--teacher", type=Path)
    confirm.add_argument("--character", choices=PROFILES, default=DEFAULT)
    args = cli.parse_args()

    # Limit BLAS before importing NumPy, especially when collecting with multiple processes.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if args.command == "discover":
        from .discover import discover

        discover(
            args.records,
            args.output,
            args.min_runs,
            args.limit,
            args.include_starters,
            args.model,
            args.teacher,
            args.workers,
        )
        return
    char = args.character
    profile = PROFILES[char or DEFAULT]
    if args.command == "heart":
        if args.strategy is None:
            args.strategy = "survival" if char == DEFAULT else "adaptive"
        if args.strategy in ("rescue", "defend", "survival") and char != DEFAULT:
            cli.error("rescue, survival and defend are for Ironclad")
    if (
        args.command in ("eval", "heart")
        and args.strategy in ("expedition", "specialist", "ascent", "adaptive")
        and char not in SEARCH_CHARACTERS
    ):
        cli.error(f"{args.strategy} requires Defect, Watcher or Silent")
    if getattr(args, "strategy", None) == "defect-act1" and char != "defect":
        cli.error("defect-act1 requires --character defect")
    if getattr(args, "strategy", None) == "deep" and char not in ("defect", "watcher"):
        cli.error("deep requires --character defect or watcher")
    folder = profile.directory(Path("runs/a20"))
    if args.command in ("collect", "transfer") and not profile.teacher:
        cli.error(f"No public teacher registered for {char}. Use search-train --character {char}.")
    if args.command in ("collect", "transfer", "heart", "confirm"):
        args.teacher = args.teacher or folder / "teacher"
    if args.command in ("collect", "transfer", "imitate"):
        args.data = args.data or folder / "data"
    if args.command == "collect":
        from .teacher import collect

        collect(args.teacher, args.data, args.seed, args.episodes, args.workers, char)
        return

    import torch

    torch.set_num_threads(1)
    if args.command in ("imitate", "transfer", "search-train") and args.holdout >= args.episodes:
        cli.error("holdout must be smaller than episodes")
    if args.command == "search-train":
        from .apprentice import train_search

        train_search(
            args.output or folder / ("specialist" if args.specialist else "search"),
            char,
            args.seed,
            args.episodes,
            args.holdout,
            args.epochs,
            args.updates,
            args.reuse,
            specialist=args.specialist,
        )
        return
    if args.command in ("heart", "confirm"):
        packaged = profile.directory(Path("models/a20"))
        if profile.teacher:
            checkpoint = "transfer.npz"
        elif args.command == "heart" and args.strategy in ("defect-act1", "deep"):
            checkpoint = "keyed.npz"
        elif args.command == "heart" and args.strategy in ("specialist", "ascent"):
            # Preserve the reference runs, including all three recorded Heart kills.
            checkpoint = "specialist.npz"
        else:
            checkpoint = "paired.npz"
        args.model = args.model or packaged / checkpoint
        if not args.model.is_file():
            cli.error(
                f"Missing {args.model}. Train using tune --character {char} --from-scratch or supply a checkpoint."
            )
    if args.command == "confirm":
        from .discover import confirm

        confirm(
            args.model,
            args.teacher,
            char,
            args.act,
            args.first,
            args.other,
            args.seed,
            args.start,
            args.episodes,
            args.workers,
            args.output or folder / "confirmation",
        )
    elif args.command == "heart":
        from .heart import evaluate

        evaluate(
            args.teacher,
            args.model,
            args.output or folder / "heart.jsonl",
            args.seed,
            args.start,
            args.episodes,
            args.workers,
            char,
            args.strategy,
        )
    elif args.command == "replay":
        from .heart import verify

        verify(args.records, args.csv, args.model, args.seed, args.start, args.episodes, char)
    elif args.command == "transfer":
        from tempfile import TemporaryDirectory

        from .transfer import train
        from .transfer_data import extract

        with TemporaryDirectory() as temp:
            extract(args.teacher, args.data, Path(temp), range(args.episodes), args.workers, char)
            train(
                sorted(Path(temp).glob("*.npz")),
                args.output or folder / "transfer.npz",
                args.holdout,
                args.epochs,
                args.seed,
                char,
            )
    elif args.command == "imitate":
        from .imitate import imitate

        imitate(
            args.data,
            args.output or folder / "imitation.npz",
            args.episodes,
            args.holdout,
            args.epochs,
            args.seed,
            char,
        )
    elif args.command == "tune":
        from .tune import tune

        if args.envs * args.horizon < 2:
            cli.error("training needs at least two decisions per update")
        if args.from_scratch and args.model:
            cli.error("Supply either --from-scratch or an existing model")
        source = None if args.from_scratch else (args.model or folder / "imitation.npz")
        tune(
            source,
            args.output or folder / "student.npz",
            args.seed,
            args.updates,
            args.envs,
            args.horizon,
            char,
        )
    else:
        from .evaluate import evaluate

        evaluate(
            args.models,
            args.csv or folder / "evaluation.csv",
            args.seed,
            args.episodes,
            args.start,
            not args.no_assist and args.strategy != "none",
            char,
            args.strategy,
            args.batch_size,
        )


if __name__ == "__main__":
    main()
