"""Use one other public search at its first disagreement, then return to continued."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_forks import validate
from scripts.verify_watcher_lines import paired, records
from scripts.watcher_fresh import PLAN
from scripts.watcher_fresh_battles import PUBLIC
from scripts.watcher_fresh_remaining import lookup
from scripts.watcher_interventions import one_move
from scripts.watcher_misses import first_difference


def nominations(policies):
    """The two policies have seen identical states up to and including this decision."""
    reference = policies["continued"]["moves"]
    result = {}
    for method in PUBLIC[1:]:
        moves = policies[method]["moves"]
        if reference == moves:
            result[method] = None
        else:
            i = first_difference(reference, moves)
            result[method] = i + 1, moves[i]
    return result


def controls(entries, battles, saved=None, *, reinfer=False):
    """The single-change study omitted existing wins. Check what the rule costs on them."""
    results = {}
    for seed, row in battles.items():
        public = row["public"]
        if not public["continued"]["stats"]["win"]:
            continue
        entry = study.entrance(entries[seed])
        played = public["continued"]["moves"]
        keys = sorted(set(nominations(public).values()) - {None})
        if saved is None:
            branches = [
                one_move(entry, played, step - 1, action, keep_losses=True) for step, action in keys
            ]
        else:
            branches = saved[seed]
        if [(r["step"], r["action"]) for r in branches] != keys:
            raise ValueError("Wrong control alternatives")
        for branch in branches:
            validate(entry, played, branch, reinfer)
        results[seed] = branches
    if saved is not None and saved.keys() != results.keys():
        raise ValueError("Wrong control seeds")
    return results


def compare(battles, forced, losses, control):
    reference = {s for s, r in battles.items() if r["public"]["continued"]["stats"]["win"]}
    if (
        control.keys() != reference
        or losses.keys() != battles.keys() - reference - forced
        or not forced <= battles.keys() - reference
    ):
        raise ValueError("Inconsistent reference split")
    won = {method: set() for method in PUBLIC[1:]}
    changed = Counter()
    for seed, row in battles.items():
        branches = control[seed] if seed in reference else losses.get(seed, [])
        outcomes = {(b["step"], b["action"]): b["win"] for b in branches}
        if len(outcomes) != len(branches):
            raise ValueError("Duplicate control decision")
        for method, choice in nominations(row["public"]).items():
            changed[method] += choice is not None
            if seed in forced:
                continue
            if choice is not None and choice not in outcomes:
                raise ValueError("Missing nominated alternative")
            success = seed in reference if choice is None else outcomes[choice]
            if success:
                won[method].add(seed)
    return {
        method: {
            **paired(reference, seeds),
            "changed": changed[method],
            "gains": sorted(seeds - reference, key=int),
            "losses": sorted(reference - seeds, key=int),
        }
        for method, seeds in won.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PLAN.parent)
    p.add_argument("--input", type=Path, help="Use a freshly generated single.jsonl.gz")
    p.add_argument("--output", type=Path, help="Generate a report instead of verifying it")
    p.add_argument("--reinfer", action="store_true", help="Recompute play on the control seeds")
    args = p.parse_args()
    saved = None
    if not args.output:
        saved = json.loads((args.root / "first.json").read_text(encoding="utf8"))
    entries, _, states = lookup(args.root)
    battles = records(args.root / "battles.jsonl.gz")
    forced = {s for s, state in states.items() if state == "death"}
    rows = records(args.input or args.root / "single.jsonl.gz")
    losses = {s: r["branches"] for s, r in rows.items()}
    study.setup()
    data = controls(
        entries, battles, saved["controls"] if saved is not None else None, reinfer=args.reinfer
    )
    report = {"comparison": compare(battles, forced, losses, data), "controls": data}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    elif report != saved:
        raise ValueError("Different first-disagreement results")
    print(json.dumps(report["comparison"], indent=2))


if __name__ == "__main__":
    main()
