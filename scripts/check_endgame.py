"""Recount v1.8 comparisons and replay the archived late fights and full random draws."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sts_env import eval_seed

from scripts import seed_audit
from scripts.model_versions import check_versions
from scripts.version_stats import summarize

ROOT = Path("experiments/browser-v1.8")
EARLIER = Path("experiments/generalization-v1.7")
START = {"silent": 56, "defect": 55, "watcher": 55}
SILENT_MASTER = 853971203


def draws(plan):
    """The same blind draws are paired across policies and across both characters."""
    if (
        plan["count"] != 2048
        or plan["prefix"] != "v1.7"
        or plan["primary"] != 57
        or list(plan["masters"]) != ["blind1", "blind2"]
    ):
        raise ValueError("Unexpected endgame evaluation plan")
    seen = {
        int(r["seed"])
        for path in (EARLIER, EARLIER / "repeats")
        for r in seed_audit.read_rows(path / "rows.jsonl.gz")
    }
    panels = {}
    for name, master in plan["masters"].items():
        count = plan["count"]
        panel = {
            "format": 1,
            "masters": [seed_audit.FIXED, master],
            "counts": {h: [1, count] for h in seed_audit.MODELS},
        }
        jobs = seed_audit.tasks(panel)
        seeds = [seed for p, h, _, seed in jobs if p == "fresh" and h == "defect"]
        if len(seeds) != count or not seen.isdisjoint(seeds):
            raise ValueError("Reused endgame seed")
        seen.update(seeds)
        panels[name] = seeds
    return [
        (name, h, i, seed)
        for h in ("defect", "watcher")
        for name, seeds in panels.items()
        for i, seed in enumerate(seeds)
    ]


def historical(rows):
    earlier = {"dev": 351622701, "check": 351622773, "replicate": 351622927}
    seen = set()
    for row in rows:
        panel, h, i, seed = seed_audit.row_key(row)
        master = SILENT_MASTER if h == "silent" else earlier[panel]
        key = h, seed
        if eval_seed(master, i) != seed or key in seen or row["floors"][0] < START[h]:
            raise ValueError("Invalid historical case")
        seen.add(key)
        yield row


def remaining():
    """The last 98,656 Silent starts were outside the v1.7 release tables."""
    with gzip.open(ROOT / "remaining.csv.gz", "rt", encoding="utf8") as f:
        for i, r in zip(range(345760, 444416), csv.DictReader(f), strict=True):
            if i != int(r["index"]) or eval_seed(SILENT_MASTER, i) != int(r["seed"]):
                raise ValueError("Unexpected overnight start")
            a, b = int(r["prior_floor"]), int(r["city_floor"])
            p = float(r["estimate"]) if r["estimate"] else None
            if not (
                0 <= a == b < 33
                if p is None
                else 0 <= p <= 1 and min(a, b) >= 33 and max(a, b) <= 57
            ):
                raise ValueError("Invalid branch")
            before = b if p is not None and p < 0.5 else a
            after = b if p is not None and 0.005 <= p < 0.9 else a
            if (before, after) != (int(r["v16_floor"]), int(r["v17_floor"])):
                raise ValueError("Incorrect City threshold")
            yield before, after


def totals():
    plan = json.loads((ROOT / "plan.json").read_text(encoding="utf8"))
    groups = seed_audit.grouped_floors(draws(plan), seed_audit.read_rows(ROOT / "blind.jsonl.gz"))
    records = historical(seed_audit.read_rows(ROOT / "prior.jsonl.gz"))
    for row in records:
        groups.setdefault(("historical", row["hero"]), []).append(row["floors"])
    for (panel, hero), values in groups.items():
        yield {"panel": panel, **summarize(hero, ["v1.7", "v1.8"], np.asarray(values))}
    yield {
        "panel": "remaining",
        **summarize("silent", ["v1.6", "v1.7"], np.asarray(list(remaining()))),
    }


def charts():
    groups = {h: [] for h in ("watcher", "defect")}
    for row in seed_audit.read_rows(ROOT / "blind.jsonl.gz"):
        groups[row["hero"]].append(row["floors"])
    result = []
    for hero, values in groups.items():
        summary = summarize(hero, ["v1.7", "v1.8"], np.asarray(values))
        summary["stages"] = [stage for stage in summary["stages"] if stage["floor"] >= 55]
        result.append({"panel": "trial", **summary})
    return result


def main():
    info = check_versions()
    if START != {h: spec["final"]["first"] for h, spec in info["trial"].items()}:
        raise ValueError("Changed trial entry floor")
    print(seed_audit.report(totals()), flush=True)
    for name in ("prior", "blind"):
        seed_audit.replay(seed_audit.read_rows(ROOT / f"{name}.jsonl.gz"), shared_until=START)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
