"""Allocate larger, complete Watcher Heart trees using repeated sampling of open games."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records
from scripts.verify_watcher_revisit import check_exhaustion
from scripts.watcher_exhaust import DEFAULT
from scripts.watcher_exhaust import solve as exhaust
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_proofs import check, estimate, save
from scripts.watcher_revisit import jobs as previous

WIDTH = 256
REPEATS = 3
LIMIT = 1 << 24


def unresolved(fresh=False):
    """Freeze both groups after the resource search, including previous budget stops."""
    root = PLAN.parent if fresh else DATA
    revisit = records(root / "revisit.jsonl.gz")
    middle = records(root / "midturn.jsonl.gz")
    guided = records(root / "guided.jsonl.gz")
    resources = records(root / "resources.jsonl.gz")
    old = records(root / ("remaining.jsonl.gz" if fresh else "enumerated.jsonl.gz"))
    initial = records(root / ("battles.jsonl.gz" if fresh else "trees.jsonl.gz"))
    for group, source, _ in previous(fresh):
        key = source["seed"]
        row = revisit.pop(key)
        if row["actions"] or row.get("status") == "death":
            continue
        if key in middle:
            if middle.pop(key)["actions"]:
                continue
            if guided.pop(key)["actions"]:
                continue
            if key in resources and resources.pop(key)["actions"]:
                continue
        prior = old[key]["tree"] if fresh else old.get(key, initial[key])
        if "budget" in row:
            prior = row
        if prior is None:
            # The first fresh evaluation tried a small tree before recording an open loss.
            prior = dict(initial[key]["offline"]["tree"], budget=DEFAULT)
        if prior["status"] != "open" or prior["reason"] != "budget":
            raise ValueError("Earlier tree was not stopped at its budget")
        if not 0 < prior["nodes"] <= prior["budget"]:
            raise ValueError("Invalid previous tree size")
        yield group, source, prior["budget"]
    if revisit or middle or guided or resources:
        raise ValueError("Unmatched results of previous searches")


def measure(job):
    group, source, budget = job
    seed = source["seed"]
    entry = study.entrance(source)
    values = [list(estimate(entry, int(seed) + (i << 64), WIDTH)) for i in range(1, REPEATS + 1)]
    return {
        "seed": seed,
        "panel": group,
        "previous_budget": budget,
        "probes": values,
        "median": median(size for size, _ in values),
    }


def budget(probe):
    """Allow twice the next power of two, and at least twice the earlier cap."""
    center = probe["median"]
    prior = probe["previous_budget"]
    if type(center) is not int or center <= 0 or type(prior) is not int or prior < 0:
        raise ValueError("Invalid size estimate or previous budget")
    if max(center, prior) > LIMIT:
        return 0
    return 2 << (max(center, prior, 1 << 22) - 1).bit_length()


def validate(job, row):
    """Check the sampling schedule and exclusions before using a saved outcome."""
    panel, source, prior = job
    if (row["panel"], row["seed"], row["previous_budget"]) != (panel, source["seed"], prior):
        raise ValueError("Different entrance or previous budget")
    probes = row["probes"]
    if (
        len(probes) != REPEATS
        or any(
            type(n) is not int or n <= 0 or type(d) is not int or not 1 <= d <= 31
            for n, d in probes
        )
        or median(n for n, _ in probes) != row["median"]
    ):
        raise ValueError("Invalid repeated estimate")
    limit = budget(row)
    tree = row["tree"]
    if (tree is None) != (limit == 0):
        raise ValueError("Different set of larger trees")
    if not limit:
        return "skipped"
    if (
        tree["seed"] != row["seed"]
        or tree["panel"] != panel
        or tree["nodes"] <= prior
        or tree["hp"] <= 0
    ):
        raise ValueError("Wrong or incomplete tree")
    return check_exhaustion(source, tree, tree["hp"], limit, False)


def cache_file(cache, job):
    source = json.dumps([job, WIDTH, REPEATS, LIMIT], sort_keys=True).encode()
    tag = hashlib.sha256(source).hexdigest()[:20]
    return cache / f"{job[1]['seed']}-{tag}.json"


def store(path, row):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(row), encoding="utf8")
    temp.replace(path)


def run(job, *, cache=None):
    """Resume at seed boundaries or between enumeration and independent replay."""
    group, source, _ = job
    path = cache_file(cache, job) if cache else None
    if path and path.exists():
        row = json.loads(path.read_text(encoding="utf8"))
        validate(job, row)
        return row
    raw = path.with_suffix(".raw") if path else None
    if raw and raw.exists():
        row = json.loads(raw.read_text(encoding="utf8"))
    else:
        row = measure(job)
        limit = budget(row)
        row["tree"] = exhaust((group, source, limit)) if limit else None
        if raw and limit:
            store(raw, row)
    if row["tree"] is not None:
        row["tree"] = check((source, row["tree"]), details=True)
    validate(job, row)
    if path:
        store(path, row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path)
    p.add_argument("--cache", type=Path, help="Resume completed searches and verification")
    args = p.parse_args()
    out = args.output or (ROOT if args.fresh else study.ROOT) / "resolution.jsonl.gz"
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(out, pool.map(partial(run, cache=args.cache), unresolved(args.fresh)))


if __name__ == "__main__":
    main()
