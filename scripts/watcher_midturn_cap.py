"""Probe whether a damage target per turn helps solve the closest remaining fights."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN
from scripts.watcher_late import DrawLines
from scripts.watcher_midturn import jobs, rebuild
from stsbot.a20.rescue import INVINCIBLE
from stsbot.a20.review import restore


def capacity(obs):
    p = obs["powers"]
    return np.where(p[:, :, 1] == INVINCIBLE, p[:, :, 2], 0).max(1)


class Quota(DrawLines):
    def _rank_wave(self, kids, out, paths, rows, moves):
        values, merit, incoming, keys = super()._rank_wave(kids, out, paths, rows, moves)
        cap = capacity(out)
        sc = out["scalars"]
        turns = self.target - sc[:, self.turn]
        boss = out["monsters"][:, 0, 3]
        due = boss - np.maximum(0, turns) * self.limit
        short = np.clip(due - cap, 0, self.limit)
        # Reward keeping a kill by the target turn in reach. This is a ranking term only.
        demand = np.clip(due, -20, self.limit)
        penalty = self.scale * (2.5 * short + demand)
        # On the target turn, favor spending the last energy to push damage.
        # Earlier, keep block lines that can reach another turn.
        final = (turns <= 0) & (short == 0)
        safety = np.minimum(incoming, sc[:, 4] + 6)
        opening = np.where(final, 3.5 * safety + 16 * np.minimum(sc[:, 7], 8), -0.85 * safety)
        bonus = np.where(final, -0.55 * sc[:, 6], np.minimum(sc[:, 6], sc[:, 67]))
        return values - penalty, merit - penalty + opening + bonus, incoming, keys


# Backtrack turns, extra target turn, beam width, hand, guard, noise, quota weight.
ATTEMPTS = (
    (0, 0, 320, 0.3, 3, 16, 1.0),
    (1, 0, 368, 0.7, 5, 29, 1.8),
    (2, 0, 352, 0.9, 2, 18, 1.3),
    (3, 0, 400, 0.65, 4, 48, 1.5),
    (5, 0, 448, 0.6, 3.5, 32, 1.15),
    (2, 1, 384, 1.25, 6, 15, 0.7),
    (4, 1, 416, 0.8, 7, 37, 1.0),
    (20, 0, 480, 1.15, 4.5, 62, 1.5),
)


def quota_starts(states):
    """Estimate future capacity from real first decisions on this path only."""
    turns = {}
    for i, state in enumerate(states):
        obs = state.observation()
        t = int(obs["scalars"][0, study.s["turn"]])
        if t not in turns:
            turns[t] = (i, int(obs["monsters"][0, 0, study.enemy_hp]), int(capacity(obs)[0]))
    limit = max(amount for _, _, amount in turns.values())
    if limit <= 0:
        raise ValueError("No invincibility power")
    goal = max(turns)
    first_late = next(
        (t for t, (_, hp, cap) in turns.items() if hp > cap + (goal - t) * limit), goal
    )
    return turns, limit, goal, max(1, first_late - 1)


def quota_run(job):
    panel, source, info, updates, low = job
    entry = study.entrance(source)
    path, states = rebuild(entry, info, updates, low)
    turns, limit, goal, pivot = quota_starts(states)
    trials = []
    acts = []
    for j, (back, extra, width, hand, guard, noise, scale) in enumerate(ATTEMPTS):
        turn = max(1, pivot - back)
        i = turns[turn][0]
        restore(study.game, states[i].copy())
        beam = Quota(study.game, width, hand, guard, noise, 1201 + j)
        beam.target = goal + extra
        beam.limit = limit
        beam.scale = scale
        tail = beam.finish(turns=20, first_turn=turn)
        if beam.invalid or study.game.env.pool_live:
            raise ValueError("Incomplete quota search")
        trials.append([i, turn, beam.nodes, beam.last_turn, beam.nearest])
        if tail:
            acts = path[:i] + tail
            if not replay(study.game, entry, acts, "midturn")[0]:
                raise ValueError("Missing quota win")
            break
    return {
        "seed": source["seed"],
        "panel": panel,
        "goal": goal,
        "limit": limit,
        "pivot": pivot,
        "attempts": trials,
        "actions": acts,
    }


def selected():
    for fresh in (False, True):
        root = PLAN.parent if fresh else DATA
        rows = records(root / "midturn.jsonl.gz")
        for job in jobs(fresh):
            row = rows.pop(job[1]["seed"])
            if not row["actions"] and job[-1] <= 100:
                yield job
        if rows:
            raise ValueError("Different mid-turn cohort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = parser.parse_args()
    cases = list(selected())
    if args.seed is not None:
        cases = [job for job in cases if job[1]["seed"] == args.seed]
        if len(cases) != 1:
            parser.error("Seed not in the damage target study")
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        result = list(pool.map(quota_run, cases))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        reference = json.loads((DATA / "midturn-cap.json").read_text(encoding="utf8"))
        if args.seed is not None:
            reference = [row for row in reference if row["seed"] == args.seed]
        if reference != result:
            raise ValueError("Different damage target results")
    for job, row in zip(cases, result, strict=True):
        nearest = min(t[-1] for t in row["attempts"])
        print(row["seed"], job[-1], nearest, "win" if row["actions"] else "open")


if __name__ == "__main__":
    main()
