"""How long do the new retrospective Watcher wins need corrections to public play?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_handoff import summarize, verify_case
from scripts.verify_watcher_lines import records
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_fresh_remaining import lookup
from scripts.watcher_handoff import run
from scripts.watcher_proofs import save


def jobs(root, panel):
    """All wins missed by every public method, with their first verified witness."""
    entries, wins, _ = panel
    for battle in read_rows(root / "battles.jsonl.gz"):
        seed = battle["seed"]
        if battle["offline"] is None or seed not in wins:
            continue
        ((method, guide),) = wins[seed].items()
        public = battle["public"]["continued"]
        if public["stats"]["win"] or not guide:
            raise ValueError("Invalid handoff source")
        yield "fresh", entries[seed], method, guide, public["moves"]


def verify(root, seed=None, recompute=False):
    study.setup()
    rows = records(root / "handoff.jsonl.gz")
    cases = []
    for job in jobs(root, lookup(root)):
        key = job[1]["seed"]
        row = rows.pop(key)
        if seed and key != seed:
            continue
        if recompute:
            moves, stats = study.play(study.entrance(job[1]), public=True, later=True)
            if moves != job[-1] or stats["win"]:
                raise ValueError("Different unmodified public play")
        case = verify_case(job, row, recompute=recompute, show=bool(seed))
        if seed:
            return case
        cases.append(case)
    if seed:
        raise ValueError("No correction study for this seed")
    if rows:
        raise ValueError("Unexpected handoff")
    return {"summary": summarize(cases), "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed")
    p.add_argument(
        "--recompute", action="store_true", help="Repeat the original and corrected play"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.root or (ROOT if args.run else PLAN.parent)
    if args.run:
        if args.seed or args.recompute or args.output:
            p.error("--seed, --recompute and --output apply to verification")
        with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
            save(root / "handoff.jsonl.gz", pool.map(run, jobs(root, lookup(root))))
        return
    if args.seed and args.output:
        p.error("--output requires the full report")
    report = verify(root, args.seed, args.recompute)
    if (
        root == PLAN.parent
        and not args.seed
        and report != json.loads((root / "handoff.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different correction report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report if args.seed else report["summary"], indent=2))


if __name__ == "__main__":
    main()
