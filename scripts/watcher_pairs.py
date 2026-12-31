"""Enumerate two changes to continued on Watcher wins unrecovered by any single change."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_lines import DATA, records
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_fresh_handoff import selected
from scripts.watcher_handoff import jobs as archive_jobs
from scripts.watcher_interventions import alternatives, one_move
from scripts.watcher_proofs import save

STAGES = ("guided", "resources")


@dataclass
class Case:
    panel: str
    source: dict
    stage: str
    played: list
    singles: list

    @property
    def seed(self):
        return self.source["seed"]


def cases(fresh=False):
    """Freeze the two searches, their original losses and every recorded first change."""
    root = PLAN.parent if fresh else DATA
    singles = {}
    if fresh:
        singles = {s: r["branches"] for s, r in records(root / "single.jsonl.gz").items()}
    seen = set()
    for stage in STAGES:
        if not fresh:
            singles = {}
            for row in read_rows(root / f"{stage}-interventions.jsonl.gz"):
                singles.setdefault(row["seed"], []).append(row)
        guides = selected(root, stage) if fresh else archive_jobs(stage)
        for panel, source, name, _, played in guides:
            key = source["seed"]
            changes = singles.pop(key)
            if not changes or key in seen or name != stage:
                raise ValueError("Missing or duplicate single-change group")
            seen.add(key)
            if not any(r["win"] for r in changes):
                yield Case(panel, source, stage, played, changes)
        if not fresh and singles:
            raise ValueError("Unmatched single changes")


def after_first(case, index):
    first = case.singles[index]
    step = first["step"]
    if not 1 <= step <= len(case.played) or first["action"] == case.played[step - 1]:
        raise ValueError("Expected a different first action")
    return [*case.played[: step - 1], first["action"], *first["tail"]]


def second_changes(entry, case, index):
    """The first change determines the actual decision points for the next one."""
    first = case.singles[index]
    line = after_first(case, index)
    replies = []
    for i, action in alternatives(entry, line):
        if i < first["step"]:
            continue
        row = one_move(entry, line, i, action, keep_losses=True)
        replies.append([i + 1, action, row["win"], row["tail"]])
    return {"step": first["step"], "action": first["action"], "replies": replies}


def setup(games):
    study.setup()
    global inputs
    inputs = {case.seed: (study.entrance(case.source), case) for case in games}


def cache_folder(parent, case):
    packed = json.dumps(vars(case), sort_keys=True, separators=(",", ":")).encode()
    return parent / (case.seed + "-" + hashlib.sha256(packed).hexdigest()[:20])


def store(path, row):
    # A sync client can briefly hold the checkpoint open after the write on Windows.
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(row, separators=(",", ":")), encoding="utf8")
    for attempt in range(7):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.1 * 2**attempt)


def solve(task):
    key, index, path = task
    entry, case = inputs[key]
    if path and path.exists():
        row = json.loads(path.read_text(encoding="utf8"))
        first = case.singles[index]
        if (row["step"], row["action"]) != (first["step"], first["action"]):
            raise ValueError("Mismatched first change")
    else:
        row = second_changes(entry, case, index)
        if path:
            store(path, row)
    return key, row


def tasks(games, cache):
    for case in games:
        folder = cache_folder(cache, case) if cache else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        for index in range(len(case.singles)):
            yield case.seed, index, folder / f"{index}.json" if folder else None


def combine(games, results):
    groups = groupby(results, key=lambda item: item[0])
    for case, (key, group) in zip(games, groups, strict=True):
        rows = [row for _, row in group]
        if key != case.seed or len(rows) != len(case.singles):
            raise ValueError("Incomplete two-change enumeration")
        yield {"seed": key, "panel": case.panel, "stage": case.stage, "changes": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", type=Path, help="Resume at first-change boundaries")
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", help="Enumerate just one of the recorded losses")
    args = p.parse_args()
    games = [c for c in cases(args.fresh) if args.seed is None or c.seed == args.seed]
    if not games:
        p.error("No eligible case")
    root = ROOT if args.fresh else study.ROOT
    name = f"pairs-{args.seed}" if args.seed else "pairs"
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(games,)) as pool:
        answers = pool.map(solve, tasks(games, args.cache))
        save(args.output or root / (name + ".jsonl.gz"), combine(games, answers))


if __name__ == "__main__":
    main()
