"""Recompute the Silent A0 comparisons from their full action archives."""

import argparse
import json
from pathlib import Path

from scripts.silent_ascent import Choices
from scripts.silent_ascent_report import compare, replay
from scripts.silent_credit_eval import ROOT, panel
from scripts.silent_summit_report import verify_runs
from stsbot.a20.environment import Runs

ARCHIVES = Path("experiments/silent-a0")
FAST = ("fast-rest_draft_craft", "fast-a0")
SEARCH = "climb-a0_spear"


def summary(root=ARCHIVES, *, verify=False):
    schema = Runs(1, 0, character="silent", ascension=0).schema
    results = {}
    pooled = {arm: [] for arm in FAST}
    for seed, count, arms in (
        (761992, 512, FAST),
        (761993, 512, FAST),
        (681205, 256, ("live", SEARCH)),
        (761994, 256, (SEARCH,)),
    ):
        group = results[str(seed)] = {}
        control = None
        for arm in arms:
            rows = panel(ROOT if arm == "live" else root, arm, 0, seed, count, None)
            record = group[arm] = compare(rows, control)
            if control is None:
                control = rows
            if arm in pooled:
                pooled[arm].extend(rows)
            if verify:
                # Check the complete trace and final statistics, then reconstruct
                # each logged change using only the observation at that step.
                record.update(verify_runs(rows))
                profile = arm.partition("-")[2].removesuffix("_spear") or "base"
                record.update(replay(rows, Choices(schema, profile)))
    baseline = pooled[FAST[0]]
    results["fast_total"] = {
        FAST[0]: compare(baseline),
        FAST[1]: compare(pooled[FAST[1]], baseline),
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARCHIVES)
    parser.add_argument("--verify", action="store_true", help="Replay every recorded action")
    args = parser.parse_args()
    print(json.dumps(summary(args.root, verify=args.verify), indent=2, allow_nan=False))
