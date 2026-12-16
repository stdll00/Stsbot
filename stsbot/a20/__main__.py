"""Full-run A20H command line entry point."""

import argparse
import os
from pathlib import Path

from ..cli import positive, seed_value

ROOT = Path("runs/a20")


def main():
    cli = argparse.ArgumentParser(
        prog="python -m stsbot.a20", description="Ironclad A20 Heart runs"
    )
    commands = cli.add_subparsers(dest="command", required=True)
    teacher = commands.add_parser("collect", help="download pinned pi3c10 and record teacher runs")
    teacher.add_argument("--teacher", type=Path, default=ROOT / "teacher")
    teacher.add_argument("--workers", type=positive, default=3)
    bc = commands.add_parser("imitate", help="distil greedy actions and soft targets")
    for cmd in (teacher, bc):
        cmd.add_argument("--data", type=Path, default=ROOT / "data")
        cmd.add_argument("--episodes", type=positive, default=52)
    bc.add_argument("--holdout", type=positive, default=4)
    bc.add_argument("--epochs", type=positive, default=24)
    bc.add_argument("--output", type=Path, default=ROOT / "imitation.npz")
    ppo = commands.add_parser("tune", help="fine-tune imitation weights via PPO")
    ppo.add_argument("model", type=Path, nargs="?", default=ROOT / "imitation.npz")
    ppo.add_argument("--updates", type=positive, default=192)
    ppo.add_argument("--envs", type=positive, default=128)
    ppo.add_argument("--horizon", type=positive, default=32)
    ppo.add_argument("--output", type=Path, default=ROOT / "student.npz")
    test = commands.add_parser("eval", help="score student checkpoints on the same A20H seeds")
    test.add_argument("models", nargs="+", type=Path)
    test.add_argument("--episodes", type=positive, default=100)
    test.add_argument("--start", type=seed_value, default=0)
    test.add_argument("--csv", type=Path, default=ROOT / "evaluation.csv")
    test.add_argument(
        "--no-assist", action="store_true", help="disable one- and two-card combat assists"
    )
    for cmd, seed in ((teacher, 731), (bc, 42), (ppo, 107), (test, 2026)):
        cmd.add_argument("--seed", type=seed_value, default=seed)
    args = cli.parse_args()

    # Limit BLAS before importing NumPy, especially when collecting with multiple processes.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if args.command == "collect":
        from .teacher import collect

        collect(args.teacher, args.data, args.seed, args.episodes, args.workers)
        return

    import torch

    torch.set_num_threads(1)
    if args.command == "imitate":
        from .imitate import imitate

        if args.holdout >= args.episodes:
            cli.error("holdout must be smaller than episodes")
        imitate(args.data, args.output, args.episodes, args.holdout, args.epochs, args.seed)
    elif args.command == "tune":
        from .tune import tune

        if args.envs * args.horizon < 2:
            cli.error("training needs at least two decisions per update")
        tune(args.model, args.output, args.seed, args.updates, args.envs, args.horizon)
    else:
        from .evaluate import evaluate

        evaluate(args.models, args.csv, args.seed, args.episodes, args.start, not args.no_assist)


if __name__ == "__main__":
    main()
