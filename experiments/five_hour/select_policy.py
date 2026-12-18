"""Compare saved policies as they finish. Only development seeds enter the ranking."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.evaluate import score
from stsbot.a20.student import Student


def measure(path, seed, episodes):
    started = time.monotonic()
    char = path.parent.name
    model = Student.load(path, char)
    results = score(model, seed, episodes, 0, False, "none", 100)
    floors = sum(r["floor"] for r in results)
    act2, act3, act4 = (sum(r["act"] >= n for r in results) for n in (2, 3, 4))
    hearts = sum(r["heart_killed"] for r in results)
    return {
        "character": char,
        "path": path.as_posix(),
        "seed": seed,
        "episodes": episodes,
        "floor": floors / episodes,
        "act2": act2,
        "act3": act3,
        "act4": act4,
        "hearts": hearts,
        "score": (floors + 10 * act3 + 20 * act4 + 50 * hearts) / episodes,
        "seconds": round(time.monotonic() - started, 2),
    }


def watch(roots, output, wait):
    seen = set()
    if output.is_file():
        with output.open(newline="") as f:
            for r in csv.DictReader(f):
                if int(r["seed"]) != 80381 or int(r["episodes"]) != 200:
                    raise ValueError("Incompatible development results")
                seen.add(Path(r["path"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", newline="") as f:
        while True:
            finished = all((folder / "complete.json").exists() for folder in roots)
            paths = [Path("models/a20") / c / "individual.npz" for c in SEARCH_CHARACTERS]
            paths.extend(
                sorted(
                    (p for root in roots for p in root.glob("*/step-*.npz")),
                    key=lambda p: p.stat().st_mtime,
                )
            )
            for path in paths:
                if path in seen:
                    continue
                row = measure(path, 80381, 200)
                print(json.dumps(row), flush=True)
                writer = csv.DictWriter(f, fieldnames=list(row))
                if not seen:
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                seen.add(path)
            if finished or not wait:
                break
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    watch(args.roots, args.output, args.wait)
