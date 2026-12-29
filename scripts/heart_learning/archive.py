"""Historical Watcher cases. Only the training split exposes retrospective witnesses."""

import json

from scripts.seed_audit import read_rows
from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_coverage import sources
from scripts.watcher_fresh import PLAN
from scripts.watcher_fresh_battles import cohort
from scripts.watcher_witness import current_panel


def training():
    """Join by seed, never by the position in a concatenation of studies."""
    _, wins, status = current_panel()
    continued = records(DATA / "continued.jsonl.gz") | records(DATA / "repeat.jsonl.gz")
    variants = [records(DATA / f"{name}.jsonl.gz") for name in ("wide", "both", "carry")]
    result = {}
    for _, source in sources():
        seed = source["seed"]
        control = continued.pop(seed)
        line = control["continued"]
        if seed in result:
            raise ValueError("Duplicate training seed")
        # Keep a few different completed losses as negatives. Unexplored actions
        # are not assumed to lose. A known win is checked again before fitting.
        lost = [] if control["stats"]["continued"]["win"] else [line]
        for group in variants:
            row = group.pop(seed)
            if not row["stats"]["win"] and row["moves"] not in lost:
                lost.append(row["moves"])
        result[seed] = {
            "source": source,
            "reference": {"moves": line, "stats": control["stats"]["continued"]},
            "status": status[seed],
            "wins": wins.get(seed, {}),
            "losses": lost,
        }
    if continued or any(variants) or result.keys() != status.keys():
        raise ValueError("Incomplete training archive")
    return result


def development():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    public = read_rows(PLAN.parent / "battles.jsonl.gz")
    result = {}
    for source, battle in zip(cohort(PLAN.parent / "runs.jsonl.gz", plan), public, strict=True):
        seed = source["seed"]
        if seed != battle["seed"] or source["index"] != battle["index"] or seed in result:
            raise ValueError("Mismatched development cases")
        result[seed] = {"source": source, "reference": battle["public"]["continued"]}
    return result
