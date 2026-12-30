"""Fit offer-relative boss card and relic values on archived A20H branches."""

import gzip
import json
from collections import defaultdict
from statistics import fmean

from scripts.silent_deck_train import ROOT, SHARDS, TRIALS

DATA = ROOT / "silent-deck"


def progress(result):
    floor, act, _ = result
    return min(floor - 16, 18) / 18 + int(act >= 3) + 0.25 * int(floor >= 50)


def fit(records):
    # Compare only within an offer and world, then shrink toward no change.
    # The unit of support is an offer, not the number of draws sampled for it.
    effects = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in records:
        key = row["index"], row["step"]
        names = row["names"]
        worlds = row["scores"]
        if key in seen or len(worlds) != TRIALS or any(len(w) != len(names) for w in worlds):
            raise ValueError("Duplicate or incomplete boss panel")
        seen.add(key)
        scores = [fmean(map(progress, branch)) for branch in zip(*worlds, strict=True)]
        center = fmean(scores)
        for name, value in zip(names, scores, strict=True):
            effects[row["kind"]][name].append(value - center)
    return {
        kind: {
            name: {"offers": len(values), "value": round(sum(values) / (20 + len(values)), 6)}
            for name, values in table.items()
        }
        for kind, table in effects.items()
    }


def panels():
    for i in range(SHARDS):
        with gzip.open(DATA / f"choices-{i}.jsonl.gz", "rt", encoding="utf8") as f:
            yield from map(json.loads, f)


if __name__ == "__main__":
    (DATA / "boss.json").write_text(
        json.dumps(fit(panels()), sort_keys=True, indent=2) + "\n", encoding="utf8", newline="\n"
    )
