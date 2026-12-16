"""Command line entry point, run with python -m stsbot."""

import argparse
import csv
from pathlib import Path

import torch

from .combat import ENCOUNTERS
from .evaluate import Result, evaluate
from .ppo import Policy, TrainConfig, train


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def seed_value(value):
    n = int(value)
    if not 0 <= n < 2**63:
        raise argparse.ArgumentTypeError("expected an integer between 0 and 2^63 - 1")
    return n


def parser():
    cli = argparse.ArgumentParser(
        prog="python -m stsbot", description="Ironclad A0 combat training and evaluation"
    )
    commands = cli.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train a masked PPO model; print CSV progress")
    training.add_argument("--output", type=Path, help="checkpoint path (default: runs/REWARD.pt)")
    training.add_argument("--reward", choices=["hp", "win"], default=TrainConfig.reward)
    training.add_argument("--seed", type=seed_value, default=TrainConfig.seed)
    training.add_argument("--updates", type=positive, default=TrainConfig.updates)
    training.add_argument("--envs", type=positive, default=TrainConfig.envs)
    training.add_argument("--horizon", type=positive, default=TrainConfig.horizon)

    evaluation = commands.add_parser(
        "eval", help="compare PPO and hybrid play against both baselines"
    )
    evaluation.add_argument("models", nargs="*", type=Path)
    evaluation.add_argument("--episodes", type=positive, default=1000)
    evaluation.add_argument("--csv", type=Path, help="write one row per policy and seed index")
    play = commands.add_parser("play", help="trace a single fight in the evaluation set")
    play.add_argument("model", type=Path)
    play.add_argument("--ppo-only", action="store_true", help="disable the lethal check")
    for cmd in (evaluation, play):
        cmd.add_argument("--seed", type=seed_value, default=2026)
        cmd.add_argument("--start", type=seed_value, default=0, help="first evaluation seed index")
    return cli


def report(name: str, results: list[Result]):
    for group in ("all", *ENCOUNTERS):
        rows = [r for r in results if group == "all" or r.encounter == group]
        if not rows:
            continue
        wins = sum(r.won for r in rows)
        hp = sum(r.hp for r in rows) / len(rows)
        decisions = sum(r.decisions for r in rows) / len(rows)
        print(
            f"{name:<24} {group:<9} {wins:>5}/{len(rows):<5} "
            f"{wins / len(rows):>7.2%} {hp:>8.3f} {decisions:>9.2f}"
        )


def policies(models: list[Path]):
    yield "random", "random", False
    yield "rules", "rules", False
    for path in models:
        model = Policy.load(path)
        yield str(path), model, False
        yield f"{path}+hybrid", model, True


def main():
    cli = parser()
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        if args.envs * args.horizon < 2:
            cli.error("training needs at least two decisions per update")
        config = TrainConfig(args.seed, args.updates, args.envs, args.horizon, args.reward)
        train(config).save(args.output or Path("runs") / f"{config.reward}.pt", config)
    elif args.command == "play":
        print("Hand counts are [Strike, Defend, Bash].")
        (row,) = evaluate(
            Policy.load(args.model), 1, args.seed, args.start, hybrid=not args.ppo_only, trace=True
        )
        print(row)
    else:
        print(
            f"Evaluation seed={args.seed}, indices {args.start}..{args.start + args.episodes - 1}"
        )
        print(
            f"{'policy':<24} {'enemy':<9} {'wins':>11} {'rate':>7} {'mean HP':>8} {'decisions':>9}"
        )
        rows = []
        for name, policy, hybrid in policies(args.models):
            results = evaluate(policy, args.episodes, args.seed, args.start, hybrid=hybrid)
            report(name, results)
            if args.csv:
                rows.extend(
                    (name, args.seed, r.index, r.encounter, int(r.won), r.hp, r.decisions)
                    for r in results
                )
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("policy", "seed", "index", "encounter", "won", "hp", "decisions"))
                writer.writerows(rows)


if __name__ == "__main__":
    main()
