"""Run the published policies unchanged, using paired Neow seeds at each ascension."""

import argparse
import gzip
import json
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from sts_env import eval_seed

from scripts.model_versions import MODELS, check_versions
from scripts.play_browser import play
from scripts.seed_pages import bundle_students


def initialize(folder, teacher):
    global directory, load, releases, root, ready
    directory, root, ready = folder, teacher, False
    load = runpy.run_path(str(folder / "policy.py"))["load_policy"]
    releases = check_versions()["models"]


def run(job):
    global ready
    level, hero, seed, index = job
    if hero == "ironclad" and not ready:
        from stsbot.a20 import heart

        heart.prepare(root, hero)
        heart._init(root, MODELS[hero], hero)
        ready = True
    game_seed = int(eval_seed(seed, index))
    stats, moves = play(game_seed, releases[hero], directory, load, hero, ascension=level)
    return dict(
        character=hero,
        seed=seed,
        index=index,
        game_seed=str(game_seed),
        actions=[a for _, a in moves],
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", required=True)
    parser.add_argument("--heroes", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=473412)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bundle_students(folder)
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize, initargs=(folder, args.teacher)
        ) as pool:
            for level in args.levels:
                for hero in args.heroes:
                    path = args.output / f"{hero}-a{level}.jsonl.gz"
                    jobs = (
                        (level, hero, args.seed, i)
                        for i in range(args.start, args.start + args.episodes)
                    )
                    temp = path.with_suffix(".tmp")
                    wins = exits = 0
                    with gzip.open(temp, "wt", encoding="utf8") as f:
                        for n, row in enumerate(pool.map(run, jobs), 1):
                            print(json.dumps(row, separators=(",", ":")), file=f)
                            wins += row["heart_killed"]
                            exits += row["act"] == 4
                            if n % 32 == 0 or n == args.episodes:
                                print(level, hero, n, exits, wins, flush=True)
                    temp.replace(path)


if __name__ == "__main__":
    main()
