"""Keep distinct hidden futures offline and revisit turns leading to near wins."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_coverage import sources
from scripts.watcher_exhaust import explore
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_fresh_remaining import lookup
from scripts.watcher_hand_value import HandRank
from scripts.watcher_proofs import save
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.review import restore

TRIALS = ((224, 0.9, 3, 0, 301), (208, 0.55, 5, 28, 302), (240, 1.3, 2.5, 55, 303))
THRESHOLD = 300
BACK = (0, 1, 2, 4, 6)
LIMIT = 65536


class LateRank(HandRank):
    def _values(self, out):
        base, partial, incoming = HeartBeam._values(self, out)
        s = out["scalars"]
        hand, gap = self.options(out["cards"][:, :10], s[:, 7], incoming)
        boss = out["monsters"][:, 0, 3]
        phase = np.clip(boss / 650, 0, 1)
        # Fade the value of saved resources as the fight approaches a kill.
        setup = base + boss - 5.5 * s[:, 4]
        shift = (phase - 1) * (0.8 * setup + 3.8 * s[:, 4])
        risk = np.minimum(gap, s[:, 4] + 5)
        self.hand_power = hand
        self.setup = setup
        return (
            base + shift + self.hand * hand - self.guard * risk,
            partial + shift + 0.4 * self.hand * hand - 0.5 * self.guard * risk,
            incoming,
        )


class DrawLines(RecordedLines):
    """Group hidden draw orders only for pruning, never as proof of equivalence."""

    max_children = 16384

    def __init__(self, game, width, hand, guard, noise, stream):
        super().__init__(game, width=width, carry=width * 3 // 4, depth=28)
        self.rank = LateRank(game, hand, guard)
        self.noise = noise
        self.rng = np.random.default_rng(stream)
        self.nearest = 800
        self.near_path = []

    def _rank_wave(self, kids, out, paths, rows, moves):
        values, merit, incoming = self.rank._values(out)
        s = out["scalars"]
        hp = s[:, 4]
        boss = out["monsters"][:, 0, 3]
        world = np.zeros(len(kids), dtype=np.int64)
        live = out["terminated"] == 0
        if live.any():
            at = np.flatnonzero(live)
            j = at[boss[at].argmin()]
            if boss[j] < self.nearest:
                self.nearest = int(boss[j])
                path = paths[rows[j]]
                self.near_path = [*path[path >= 0].tolist(), int(moves[j])]
            world[live] = self.game.env.pool_world_sig(kids[live])[:, 0].view(np.int64)
        hand = out["cards"][:, :10]
        cards = hand[:, :, 0].astype(np.int64) * (hand[:, :, 1] == 1)
        state = ((cards * 101 + hand[:, :, 4] * 23 + hand[:, :, 6]) * cards).sum(1)
        state = state * 11 + s[:, 61]
        base = HeartBeam._bucket(out, values)
        plays = s[:, 10:12].astype(np.int64)
        combined = world ^ (base * 51947 + state + 573 * plays[:, 1] + 1931 * plays[:, 0])
        gap = (s[:, 67] - s[:, 6]).clip(0)
        setup = np.rint(self.rank.setup).astype(np.int64)
        potential = np.rint(self.rank.hand_power).astype(np.int64)
        keys = np.column_stack([combined, world, state, hp, boss, gap, s[:, 7], setup, potential])
        return values, merit, incoming, keys

    def distinct(self, scores, keys, width):
        order = RecordedLines.distinct(scores, keys[:, 0], len(scores))
        if len(order) <= width:
            return order
        _, world, state, hp, boss, gap, energy, setup, potential = keys[order].T
        base = scores[order]
        if self.noise:
            base = base + self.rng.normal(0, self.noise, len(order))
        race = -boss + 0.22 * base + 6 * energy
        safe = base + 8 * hp - 5 * np.minimum(gap, hp + 5)
        build = base + 0.9 * setup + 15 * energy + 0.5 * potential
        priority = np.arange(len(order), dtype=float)
        for weight, value, group in (
            (0.32, base, world),
            (0.65, base, state),
            (0.95, race, world),
            (1.4, race, state),
            (1.2, safe, world),
            (1.25, build, world),
        ):
            ranking = np.argsort(-value, kind="stable")
            _, first = np.unique(group[ranking], return_index=True)
            keep = ranking[np.sort(first)]
            priority[keep] = np.minimum(priority[keep], weight * np.arange(len(keep)))
        chosen = np.argsort(priority, kind="stable")[:width]
        return order[np.sort(chosen)]


def jobs(fresh=False):
    """Use the last completed searches before examining the extra single changes."""
    if fresh:
        entries, _, states = lookup()
        follow = records(PLAN.parent / "followup.jsonl.gz")
        final = records(PLAN.parent / "remaining.jsonl.gz")
        for seed, source in entries.items():
            if states[seed] != "open":
                continue
            prior = follow[seed]["attempts"]
            last = max(t for group in prior.values() for _, t in group)
            last = max(last, max(t for _, t in final[seed]["hand"]["attempts"]))
            yield last, "fresh", source
    else:
        previous = records(DATA / "hand-value.jsonl.gz")
        for panel, source in sources():
            row = previous.get(source["seed"])
            if row is None or row["actions"]:
                continue
            last = max(row["prior_turn"], max(t for _, t in row["attempts"]))
            yield last, panel, source


def run_beam(entry, params, turn=1):
    restore(study.game, entry.copy())
    beam = DrawLines(study.game, *params)
    moves = beam.finish(turns=20, first_turn=turn)
    if beam.invalid or study.game.env.pool_live:
        raise ValueError("Incomplete late search")
    return [beam.nodes, beam.last_turn, beam.nearest], beam.near_path, moves


def checkpoints(entry, moves, expected):
    """Rebuild true states before the first decision of each visited turn."""
    state = entry.copy()
    turns = {}
    for i in range(len(moves) + 1):
        obs = state.observation()
        if obs["scalars"][0, study.s["obs_overflow"]] or obs["scalars"][0, study.s["floor"]] != 56:
            raise ValueError("Incomplete late checkpoint")
        turn = int(obs["scalars"][0, study.s["turn"]])
        if turn not in turns:
            turns[turn] = state.copy(), moves[:i]
        if i < len(moves):
            action = moves[i]
            mask = obs["mask"][0]
            if type(action) is not int or not 0 <= action < len(mask) or not mask[action]:
                raise ValueError("Illegal near-win prefix")
            if state.step(action):
                raise ValueError("Terminal near-win prefix")
    if not moves or obs["monsters"][0, 0, study.enemy_hp] != expected:
        raise ValueError("Wrong Heart HP at checkpoint")
    return turns


def repair(entry, path, remaining):
    """A closed subtree only rules out its prefix, not the original entrance."""
    turns = checkpoints(entry, path, remaining)
    steps = []
    for back in BACK:
        turn = max(turns) - back
        if turn not in turns:
            continue
        state, prefix = turns[turn]
        if back <= 1:
            tree = explore(study.game, state, budget=LIMIT)
            tail = tree.pop("actions")
            steps.append({"back": back, "method": "tree", **tree})
            if tail:
                return steps, prefix + tail
            if tree["status"] == "death" or back == 0:
                continue
        rerun, _, tail = run_beam(state, (384, 0.35, 3, 24, 401 + back), turn)
        steps.append(
            {
                "back": back,
                "method": "beam",
                "stats": rerun,
                "status": "win" if tail else "open",
            }
        )
        if tail:
            return steps, prefix + tail
    return steps, []


def solve(job):
    last, panel, source = job
    entry = study.entrance(source)
    attempts = []
    best = 801
    path = []
    tails = []
    for params in TRIALS:
        stats, near, moves = run_beam(entry, params)
        attempts.append(stats)
        if moves:
            path = []
            break
        if stats[2] < best:
            best = stats[2]
            if best <= THRESHOLD:
                path = near
    if path:
        tails, moves = repair(entry, path, best)
    if moves and not replay(study.game, entry, moves, "late")[0]:
        raise ValueError("Invalid late victory")
    return {
        "seed": source["seed"],
        "panel": panel,
        "prior_turn": last,
        "attempts": attempts,
        "checkpoint": path,
        "tails": tails,
        "actions": moves,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = args.output or (ROOT if args.fresh else study.ROOT) / "late.jsonl.gz"
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(output, pool.map(solve, jobs(args.fresh)))


if __name__ == "__main__":
    main()
