"""Choose using only development results, then play the paired test set."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.five_hour.validate import candidate
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.evaluate import play
from stsbot.a20.student import Student


def select(logs):
    by_path = defaultdict(dict)
    for log in logs:
        lines = log.read_text().splitlines()
        if len(lines) not in (9, 18):
            raise ValueError(f"Incomplete validation: {log}")
        for line in lines:
            row = json.loads(line)
            if row["seed"] != 80384 or row["episodes"] != 320:
                raise ValueError("Use only the second development set")
            by_path[Path(row["path"])][row["strategy"], row["forecast"]] = row["score"]
    best = {}
    for path, scores in sorted(by_path.items()):
        char = path.parent.name
        raw = scores["none", "original"]
        for forecast in ("original", "refit"):
            adaptive = scores["adaptive", forecast]
            score = (adaptive + raw) / 2
            if char not in best or score > best[char]["score"]:
                best[char] = {
                    "path": path.as_posix(),
                    "forecast": forecast,
                    "score": score,
                    "standalone_score": raw,
                    "adaptive_score": adaptive,
                }
    if set(best) != set(SEARCH_CHARACTERS):
        raise ValueError("Missing character")
    return best


def batch(task):
    char, path, strategy, start, size = task
    model = Student.load(path, char)
    return play(model, 80383, size, start, strategy != "none", strategy)


def run(root, logs, output, workers):
    selected = select(logs)
    output.mkdir(parents=True, exist_ok=False)
    for char, item in selected.items():
        path = Path(item["path"])
        forecast = root / "refit" if item["forecast"] == "refit" else None
        target = output / char / "refined.npz"
        candidate(path, forecast).save(target)
        item["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    cache = root / "test"
    cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for char, item in selected.items():
            for strategy, size in (("none", 100), ("adaptive", 40)):
                previous = (
                    "forecast" if strategy == "adaptive" and char == "defect" else "individual"
                )
                before = Path("models/a20") / char / f"{previous}.npz"
                for path, label in (
                    (before, "before"),
                    (output / char / "refined.npz", item["sha256"]),
                ):
                    cached = cache / f"{char}-{strategy}-{label}.csv"
                    if not cached.exists():
                        tasks = [(char, path, strategy, i, size) for i in range(0, 1000, size)]
                        rows = [r for group in pool.map(batch, tasks) for r in group]
                        with cached.open("x", newline="") as f:
                            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                            writer.writeheader()
                            writer.writerows(rows)
                    with cached.open(newline="") as stream:
                        records = list(csv.DictReader(stream))
                    if len(records) != 1000 or any(
                        (r["character"], r["strategy"], int(r["seed"]), int(r["index"]))
                        != (char, strategy, 80383, i)
                        or int(r["illegal_actions"])
                        for i, r in enumerate(records)
                    ):
                        raise ValueError(f"Invalid test data: {cached}")
                    if path == before:
                        baseline = records
                        continue
                    filename = output / f"{char}-{strategy}.csv"
                    with filename.open("x", newline="") as f:
                        for i, (old, new) in enumerate(zip(baseline, records, strict=True)):
                            if old["game_seed"] != new["game_seed"]:
                                raise ValueError("Unpaired game seeds")
                            row = {
                                k: new[k]
                                for k in ("character", "seed", "index", "game_seed", "strategy")
                            }
                            for prefix, result in (("before", old), ("after", new)):
                                for k in (
                                    "floor",
                                    "act",
                                    "heart_killed",
                                    "keys",
                                    "outcome",
                                    "illegal_actions",
                                ):
                                    row[f"{prefix}_{k}"] = result[k]
                            if i == 0:
                                writer = csv.DictWriter(f, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                    print(char, strategy, "paired", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
