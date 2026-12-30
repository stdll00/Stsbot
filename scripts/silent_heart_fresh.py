"""Collect unmodified --deck-style runs from Neow for a fresh Heart comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts.eval_silent_deck import CHUNK, collect, concatenate, write_rows
from stsbot.cli import positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--final", action="store_true", help="Run the second, independent panel")
    args = parser.parse_args()
    seed, n, name = (965807, 32768, "final") if args.final else (965803, 16384, "fresh")
    jobs = [("deck", seed, i, CHUNK, args.cache) for i in range(0, n, CHUNK)]
    with ProcessPoolExecutor(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        paths = list(pool.map(collect, jobs))
    write_rows(args.output / f"{name}.jsonl.gz", concatenate(paths))


if __name__ == "__main__":
    main()
