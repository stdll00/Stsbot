"""Try every single change to a fresh Watcher loss, returning to continued immediately."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.seed_audit import read_rows
from scripts.verify_watcher_lines import records
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_fresh_remaining import lookup as previous
from scripts.watcher_interventions import alternatives, one_move
from scripts.watcher_misses import first_difference
from scripts.watcher_proofs import save


def jobs(root=PLAN.parent, panel=None):
    """Skip existing continued wins and proven deaths. Reuse the first handoff only."""
    entries, wins, states = previous(root) if panel is None else panel
    battles = records(root / "battles.jsonl.gz")
    handoffs = records(root / "handoff.jsonl.gz")
    if entries.keys() != battles.keys():
        raise ValueError("Different sets of Heart entrances")
    for seed, source in entries.items():
        battle = battles[seed]
        policy = battle["public"]["continued"]
        if bool(policy["stats"]["win"]) != ("continued" in wins.get(seed, {})):
            raise ValueError("Different continued outcome")
        if policy["stats"]["win"] or states[seed] == "death":
            continue
        played = policy["moves"]
        reuse = {}
        if battle["offline"] is None:
            group = "public"
        elif states[seed] == "open":
            group = "open"
        else:
            group = "retrospective"
            row = handoffs.pop(seed)
            guide = wins[seed][row["guide"]]
            index = first_difference(played, guide)
            first = row["attempts"][0]
            if first["step"] != index + 1:
                raise ValueError("Mismatched first handoff")
            reuse[index, guide[index]] = first["tail"]
        yield source, played, group, reuse
    if handoffs:
        raise ValueError("Unexpected handoff")


def solve(job):
    source, played, group, reuse = job
    entry = study.entrance(source)
    rows = [
        one_move(
            entry,
            played,
            index,
            action,
            keep_losses=True,
            saved_tail=reuse.get((index, action)),
        )
        for index, action in alternatives(entry, played)
    ]
    return {"seed": source["seed"], "group": group, "branches": rows}


def join(job, row):
    """Check the stored interventions without having to start an engine."""
    source, played, group, reuse = job
    if (row["seed"], row["group"]) != (source["seed"], group):
        raise ValueError("Wrong single-change entrance or group")
    seen = set()
    for branch in row["branches"]:
        step, action, tail = branch["step"], branch["action"], branch["tail"]
        if (
            type(step) is not int
            or not 1 <= step <= len(played)
            or type(action) is not int
            or action < 0
            or action == played[step - 1]
            or not isinstance(tail, list)
            or type(branch["win"]) is not int
            or branch["win"] not in (0, 1)
        ):
            raise ValueError("Invalid single change")
        key = step - 1, action
        if key in seen or (key in reuse and tail != reuse[key]):
            raise ValueError("Duplicate or altered single change")
        seen.add(key)
    if not reuse.keys() <= seen:
        raise ValueError("Missing first handoff")
    return row["branches"]


def lookup(root=PLAN.parent):
    """Include successful interventions. Failed single changes never prove a forced loss."""
    panel = previous(root)
    _, wins, states = panel
    rows = read_rows(root / "single.jsonl.gz")
    for job, row in zip(jobs(root, panel), rows, strict=True):
        seed = job[0]["seed"]
        for branch in join(job, row):
            if branch["win"]:
                step, action = branch["step"], branch["action"]
                path = [*job[1][: step - 1], action, *branch["tail"]]
                wins.setdefault(seed, {})[f"step-{step}-{action}"] = path
                states[seed] = "win"
    return panel


def cached(work):
    """Resume complete seeds from the same entrance, reference play and handoff."""
    job, cache = work
    if cache is None:
        return solve(job)
    source, played, group, reuse = job
    identity = json.dumps([source, played, group, sorted(reuse.items())], sort_keys=True)
    tag = hashlib.sha256(identity.encode()).hexdigest()[:20]
    path = cache / f"{source['seed']}-{tag}.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf8"))
        join(job, result)
        return result
    result = solve(job)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(result, separators=(",", ":")), encoding="utf8")
    temp.replace(path)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PLAN.parent)
    p.add_argument("--output", type=Path, default=ROOT / "single.jsonl.gz")
    p.add_argument("--cache", type=Path, help="Resume complete seeds from the same run")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        work = ((job, args.cache) for job in jobs(args.root))
        save(args.output, pool.map(cached, work))


if __name__ == "__main__":
    main()
