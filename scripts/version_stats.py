"""Compute version-to-version changes on matched A20H starts."""

import csv
import gzip
from pathlib import Path

import numpy as np
from sts_env import eval_seed

ROOT = Path("experiments/browser-v1.6")
STAGES = {
    16: "16階到達",
    33: "33階到達",
    34: "第3幕進出",
    45: "45階到達",
    50: "50階到達",
    51: "51階到達",
    55: "第4幕進出",
    56: "心臓戦到達",
    57: "心臓撃破",
}
MASTER = 853971203
START = 122880
COUNT = 20000


def read_rows(split, root=ROOT):
    with gzip.open(root / f"{split}.csv.gz", "rt") as stream:
        yield from csv.DictReader(stream)


def city_floor(row, threshold, minimum=0):
    if row["estimate"] and minimum <= float(row["estimate"]) < threshold:
        return int(row["city_floor"])
    return int(row["prior_floor"])


def benchmark(threshold, minimum=None):
    """Each row records arrivals, new arrivals, and lost arrivals relative to the previous version."""
    floors = []
    for index, (row, older) in enumerate(
        zip(read_rows("holdout"), read_rows("history"), strict=True), START
    ):
        seed = str(eval_seed(MASTER, index))
        if row["game_seed"] != seed or older["game_seed"] != seed:
            raise ValueError(f"Unmatched version comparison at index {index}")
        if not int(row["index"]) == int(older["index"]) == index:
            raise ValueError("Unordered version comparisons")
        previous = [int(older[f"v1{i}_floor"]) for i in range(5)]
        versions = [*previous, int(row["prior_floor"])]
        if minimum is not None:
            versions.append(city_floor(row, 0.5))
        versions.append(city_floor(row, threshold, minimum or 0))
        floors.append(versions)
    if len(floors) != COUNT:
        raise ValueError("Incomplete version comparisons")
    floors = np.array(floors)
    if (floors < 0).any() or (floors > 57).any():
        raise ValueError("Invalid final floor")
    if not (floors[:, 3:5].clip(max=50) == floors[:, 3:4].clip(max=50)).all():
        raise ValueError("Only the endgame changed from v1.3 to v1.4")
    if not (floors[:, 4:6].clip(max=34) == floors[:, 4:5].clip(max=34)).all():
        raise ValueError("Only Act III changed from v1.4 to v1.5")
    if not (floors[:, 5:].clip(max=33) == floors[:, 5:6].clip(max=33)).all():
        raise ValueError("First new decision must be on floor 33")
    return summarize("silent", [f"v1.{i}" for i in range(floors.shape[1])], floors)


def comparisons():
    """New-vs-old cohorts. Each column pair is measured on exactly the same seeds."""
    from scripts.model_versions import current_search

    folder = Path("experiments/browser-v1.7")
    results = []
    for hero, previous in (
        ("ironclad", "v1.0"),
        ("silent", "v1.6"),
        ("defect", "v1.2"),
        ("watcher", "v1.2"),
    ):
        if hero == "ironclad":
            rows = [
                (int(r["prior_floor"]), int(r["protected_floor"])) for r in read_rows(hero, folder)
            ]
        elif hero == "silent":
            rows = [
                (int(r["v16_floor"]), int(r["candidate_floor"]))
                for split in ("silent", "silent-repeat")
                for r in read_rows(split, folder)
            ]
        else:
            threshold = current_search(hero)["city"]["threshold"]
            rows = [
                (int(r["prior_floor"]), city_floor(r, threshold)) for r in read_rows(hero, folder)
            ]
        results.append(summarize(hero, [previous, "v1.7"], np.asarray(rows)))
    return results


def summarize(hero, versions, floors):
    stages = []
    for floor, label in STAGES.items():
        reached = floors >= floor
        delta = np.diff(reached.astype(int), axis=1, prepend=reached[:, :1].astype(int))
        rows = np.stack([reached.sum(0), (delta > 0).sum(0), (delta < 0).sum(0)], axis=1)
        stages.append({"floor": floor, "label": label, "rows": rows.tolist()})
    return {
        "hero": hero,
        "count": len(floors),
        "versions": versions,
        "stages": stages,
    }


def metrics(data):
    return [
        {
            "label": stage["label"],
            "before": stage["rows"][-2][0],
            "after": stage["rows"][-1][0],
            "unit": "回",
        }
        for stage in data["stages"]
        if stage["floor"] in (34, 45, 50)
    ]


def paired_interval(row, count):
    """95% bootstrap interval in percentage points, resampling whole matched seeds."""
    _, gained, lost = row
    # Each seed contributes +1, -1 or 0. Sample their counts without expanding the table.
    rng = np.random.default_rng(853971204)
    samples = rng.multinomial(
        count, [gained / count, lost / count, 1 - (gained + lost) / count], size=100000
    )
    changes = (samples[:, 0] - samples[:, 1]) * (100 / count)
    return np.quantile(changes, [0.025, 0.975])


if __name__ == "__main__":
    from scripts.model_versions import check_versions

    rule = check_versions()["models"]["silent"]["search"]["city"]
    data = benchmark(rule["threshold"], rule["minimum"])
    print(data["count"], *data["versions"], "gained lost")
    for stage in data["stages"]:
        rows = stage["rows"]
        print(stage["label"], *(r[0] for r in rows), *rows[-1][1:])
        if stage["floor"] == 34:
            low, high = paired_interval(rows[-1], data["count"])
            print(f"v1.7 - v1.6, 95% bootstrap interval: {low:+.3f} to {high:+.3f} pp")
