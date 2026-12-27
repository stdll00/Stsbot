"""Identify Watcher losses with a replayable winning line in the original archive."""

import json
from collections import defaultdict

from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_archive import primary, trace


def losses(schema):
    """Freeze the original development group before considering any new wins."""
    rows = records(DATA / "rows.jsonl.gz")
    actual = records(DATA / "continued.jsonl.gz")
    extended = records(DATA / "extended.jsonl.gz")
    panel = json.loads((DATA / "report.json").read_text(encoding="utf8"))["primary"]
    targets = {
        r["seed"]: r for r in panel["examples"] if r["hp"] >= 60 and "continued" not in r["won"]
    }
    if len(targets) != 13:
        raise ValueError("The original development set changed")
    for source in primary():
        seed = source["seed"]
        if seed not in targets:
            continue
        example = targets.pop(seed)
        row = rows[seed]
        policies = actual[seed]
        if row["hp"] != example["hp"] or policies["stats"]["continued"]["win"]:
            raise ValueError("Wrong development case")
        known = {}
        for key in example["won"]:
            if key == "baseline":
                start, _, won = trace(schema, int(seed), source["baseline"])
                if not won:
                    raise ValueError("Missing archive victory")
                known[key] = source["baseline"][start:]
            elif key == "extended":
                known[key] = extended[seed]["actions"]
            elif key == "best":
                known[row["source"]] = row["best"]
            else:
                known[key] = row[key]
        yield {
            "seed": seed,
            "hp": row["hp"],
            "source": source,
            "played": policies["continued"],
            "known": known,
        }
    if targets:
        raise ValueError("Missing development cases")


def first_difference(played, witness):
    for i, (a, b) in enumerate(zip(played, witness)):
        if a != b:
            return i
    raise ValueError("Opposite outcomes cannot share a whole terminal path")


def forks(played, known):
    """Keep all distinct (decision, alternative) pairs and their sources."""
    branches = defaultdict(list)
    for name, witness in known.items():
        i = first_difference(played, witness)
        branches[i, witness[i]].append(name)
    return branches
