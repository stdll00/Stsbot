"""Run the Heart learner from a repository checkout."""

import argparse
from pathlib import Path

from stsbot.cli import positive

from . import archive, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["develop"])
    parser.add_argument("--root", type=Path, default=Path("runs/heart-learning"))
    parser.add_argument("--rounds", type=positive, default=6, help="Total development rounds")
    parser.add_argument("--batch", type=positive, default=64, help="Training fights per search")
    parser.add_argument("--workers", type=positive, default=3)
    args = parser.parse_args()
    trials.run(
        args.root / "study",
        archive.training(),
        archive.development(),
        "watcher",
        rounds=args.rounds,
        batch=args.batch,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
