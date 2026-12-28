"""Branch mid-turn from the strongest surviving prefixes of unsolved Watcher fights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_bounds import certify
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_exhaust import traverse
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_late import THRESHOLD, DrawLines, checkpoints
from scripts.watcher_proofs import save
from scripts.watcher_revisit import jobs as prior_jobs
from stsbot.a20.review import restore

BUDGET = 32768
OFFSETS = (0, 1, 2, 4, 7, 11, 16, 22, 29, 37, 46, 56)
PROFILES = (
    (192, 0.3, 2.5, 24),
    (240, 0.75, 6, 39),
    (288, 1.25, 2.8, 14),
    (320, 0.5, 4.5, 50),
)


def jobs(fresh=False):
    """Use the lowest actual saved path. A minimum without a path cannot be resumed."""
    rows = records((PLAN.parent if fresh else DATA) / "revisit.jsonl.gz")
    for panel, source, info in prior_jobs(fresh):
        row = rows.pop(source["seed"])
        if row["actions"] or "estimate" in info:
            continue
        updates = [
            (a["turn"], a["improvement"], a["stats"][2])
            for a in row["attempts"]
            if "improvement" in a
        ]
        low = updates[-1][2] if updates else info["initial"]
        if low <= THRESHOLD:
            yield panel, source, info, updates, low
    if rows:
        raise ValueError("Unexpected saved fights")


def rebuild(entry, info, updates, low):
    path = info["path"]
    limit = info["initial"]
    for turn, tail, hp in updates:
        prefix = checkpoints(entry, path, limit)[turn][1] if turn > 1 else []
        if hp >= limit or turn < 1:
            raise ValueError("Expected an improved prefix")
        path = prefix + tail
        limit = hp
    return path, path_states(entry, path, low)


def path_states(entry, path, low):
    """Verify the full non-terminal path and keep a checkpoint at every step."""
    checkpoints(entry, path, low)
    states = [entry.copy()]
    for action in path:
        branch = states[-1].copy()
        if branch.step(action):
            raise ValueError("Terminal prefix")
        states.append(branch)
    return states


def alternatives(state, skip, budget):
    """Enumerate every sibling at the root, then every legal action thereafter."""
    game = study.game
    restore(game, state)
    masks = game.observe()["mask"].copy()
    if skip is not None:
        if not masks[0, skip]:
            raise ValueError("Illegal path")
        masks[0, skip] = 0
        if not masks.any():
            return {"status": "death", "nodes": 0, "leaves": 0, "depth": 0, "actions": []}
    try:
        return traverse(game, game.env.pool_roots([0], None), masks, budget)
    finally:
        game.env.pool_clear()


def backtrack(states, path):
    # Extend a completely losing tree by one parent without traversing the
    # previously enumerated child again. The connecting edge costs one node.
    closed = None
    for i in range(len(path), -1, -1):
        spent = closed["nodes"] + 1 if closed else 0
        if spent > BUDGET:
            return closed, {
                "prefix": i,
                "status": "open",
                "reason": "budget",
                "nodes": 0,
                "leaves": 0,
                "depth": 0,
                "actions": [],
            }
        row = alternatives(states[i], path[i] if i < len(path) else None, BUDGET - spent)
        if row["status"] != "death":
            if row.get("reason") not in (None, "budget"):
                raise ValueError("Incomplete prefix tree")
            return closed, dict(prefix=i, **row)
        if closed:
            row["nodes"] += spent
            row["leaves"] += closed["leaves"]
            row["depth"] = max(row["depth"], closed["depth"] + 1)
        closed = dict(prefix=i, **row)
    return closed, None


class Fork(DrawLines):
    """Exclude one known continuation at the very first decision only."""

    skip = None

    def _turn(self, wave, turn, width):
        if self.nodes == 0 and self.skip is not None:
            parents, masks, paths = wave
            masks = masks.copy()
            masks[0, self.skip] = 0
            wave = parents, masks, paths
        return super()._turn(wave, turn, width)


def positions(states, path, start):
    """Step backwards over decisions where it is possible to leave the saved line."""
    forks = []
    for i in range(start, -1, -1):
        mask = states[i].observation()["mask"][0]
        if i == len(path) or np.count_nonzero(mask) > 1:
            forks.append(i)
    for n in OFFSETS:
        if n >= len(forks):
            break
        yield forks[n]


def solve(job):
    panel, source, info, updates, low = job
    entry = study.entrance(source)
    path, states = rebuild(entry, info, updates, low)
    closed, edge = backtrack(states, path)
    result = {
        "seed": source["seed"],
        "panel": panel,
        "low": low,
        "path": path,
        "closed": closed,
        "edge": edge,
        "attempts": [],
        "actions": [],
    }
    if closed:
        certify(states[closed["prefix"]], closed, study.s["obs_overflow"])
    if not edge:
        raise ValueError("Expected a suffix, found a closed entrance")
    start = edge["prefix"]
    if edge["actions"]:
        result["actions"] = path[:start] + edge["actions"]
    else:
        for j, i in enumerate(positions(states, path, start)):
            state = states[i]
            turn = int(state.observation()["scalars"][0, study.s["turn"]])
            restore(study.game, state.copy())
            beam = Fork(study.game, *PROFILES[j % len(PROFILES)], 901 + j)
            beam.skip = path[i] if i < len(path) else None
            tail = beam.finish(turns=20, first_turn=turn)
            if beam.invalid or study.game.env.pool_live:
                raise ValueError("Incomplete branching search")
            result["attempts"].append([i, turn, beam.nodes, beam.last_turn, beam.nearest])
            if tail:
                result["actions"] = path[:i] + tail
                break
    if result["actions"] and not replay(study.game, entry, result["actions"], "midturn")[0]:
        raise ValueError("Invalid win")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or (ROOT if args.fresh else study.ROOT) / "midturn.jsonl.gz"
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(out, pool.map(solve, jobs(args.fresh)))


if __name__ == "__main__":
    main()
