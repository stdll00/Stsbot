"""Search recorded Watcher near misses while keeping different resource trade-offs."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_guided import TURNS, reference
from scripts.watcher_guided import jobs as prior_jobs
from scripts.watcher_late import DrawLines
from scripts.watcher_midturn import path_states
from scripts.watcher_midturn_cap import capacity
from scripts.watcher_proofs import save
from scripts.watcher_recorded_lines import RecordedLines
from scripts.watcher_resolution import store
from scripts.watcher_tracking import hand_codes
from stsbot.a20.rescue import INVINCIBLE
from stsbot.a20.review import V, restore

# Absolute start turn, width, alignment, power, health, urgency, extra turn.
PROFILES = (
    (1, 1200, 1.3, 1.0, 1.2, 1.85, 0),
    (2, 1056, 0.55, 1.4, 1.3, 0.75, 0),
    (1, 1440, 0.15, 0.45, 1.0, 1.0, 1),
    (1, 1312, 0.85, 1.25, 0.68, 2.8, 0),
    (3, 1472, 2.1, 1.7, 1, 1.2, 1),
    (1, 1712, 0.23, 2.0, 1.4, 1.9, 0),
    (1, 1696, 0.64, 0.7, 2.1, 1.2, 1),
    (1, 1984, 1.3, 1.7, 1.85, 0.45, 0),
)
BUFFS = [V["power"].index(name) for name in ("Strength", "Dexterity", "Plated Armor")]
THRESHOLD = 100
RETRY_HP = 150


def stage(wide):
    return "resources-wide" if wide else "resources"


def retry(wide, low, nearest):
    """In the wider cohort, keep going only if either line has reached 150 HP."""
    return not wide or min(low, nearest) <= RETRY_HP


def jobs(fresh=False, *, wide=False):
    """Use the closest recorded unfinished path after all the guided retries."""
    root = PLAN.parent if fresh else DATA
    prior = records(root / "guided.jsonl.gz")
    remaining = records(root / "resolution.jsonl.gz") if wide else {}
    for panel, source, path, low in prior_jobs(fresh):
        row = prior.pop(source["seed"])
        if row["panel"] != panel or row["low"] != low:
            raise ValueError("Different guided source")
        if row["actions"]:
            continue
        for part in row["rounds"]:
            if "nearest" in part:
                path, low = part["nearest"], part["improved"]
        if (low > THRESHOLD) != wide:
            continue
        if wide:
            tree = remaining[source["seed"]]["tree"]
            if tree is not None and tree["status"] != "open":
                raise ValueError("Already resolved resource entrance")
        yield panel, source, path, low
    if prior:
        raise ValueError("Unmatched guided search")


def resource_keys(out):
    """Approximate buckets for ranking. Ignore the damage cap when grouping buffs."""
    powers = out["powers"].astype(np.int64)
    relics = out["relics"].astype(np.int64)
    reserve = out["potions"][:, :, 1].astype(np.int64).sum(1)
    code = (powers[:, :, 0] * 1024 + powers[:, :, 1]) * 1024 + powers[:, :, 2]
    code[powers[:, :, 1] == INVINCIBLE] = 0
    buffs = (
        ((code * code + 37) * code).sum(1) * 6151
        + ((relics[:, :, 0] * 97 + relics[:, :, 1]) * relics[:, :, 0]).sum(1)
        + reserve
    )
    strength, dex, plate = [
        np.where((powers[:, :, 0] == 0) & (powers[:, :, 1] == c), powers[:, :, 2], 0).sum(1)
        for c in BUFFS
    ]
    return buffs, reserve, strength, dex, plate


class ResourceLines(DrawLines):
    """Keep competing ways to survive and finish. Only a terminal replay proves a win."""

    max_children = 40960

    def __init__(self, game, guide, index):
        _, width, self.tie, self.power, self.health, self.pace, extra = PROFILES[index]
        super().__init__(
            game, width, 0.4 + 0.25 * (index % 3), 3 + index % 4, 12 + index * 5, 3700 + index
        )
        self.carry = width
        self.guide = guide
        self.index = index
        self.goal = guide.goal + extra

    def _rank_wave(self, kids, out, paths, rows, moves):
        base, merit, incoming, keys = super()._rank_wave(kids, out, paths, rows, moves)
        s = out["scalars"]
        g = self.guide
        t = s[:, self.turn].clip(0, len(g.hp) - 1)
        boss = out["monsters"][:, 0, 3]
        hp, block, energy = s[:, 4], s[:, 6], s[:, 7]
        world = keys[:, 1]
        buffs, reserve, strength, dex, plate = resource_keys(out)
        cap = capacity(out)
        short = np.clip(boss - cap - g.limit * np.maximum(self.goal - t, 0), 0, 200)
        safety = np.minimum(incoming, hp + 5)
        hand = out["cards"][:, :10]
        benefit = (g.weights[t[:, None], hand[:, :, 0]] * (hand[:, :, 1] == 1)).sum(1)
        match = np.zeros(len(s))
        for k in (self.last_turn, self.last_turn + 1):
            if k in g.worlds:
                match += (t == k) & np.isin(world, g.worlds[k])
        offense = 0.75 * np.clip(g.boss[t] - boss, -150, 80)
        gain = self.tie * (match * 61 + benefit * 11)
        race = self.pace * (offense - 3 * short) * (t <= self.goal)
        bonus = self.power * (17 * strength + 14 * dex + 7 * plate)
        sustain = self.health * (4 * np.minimum(hp - g.hp[t], 0))
        final = (t >= self.goal) & (cap >= boss)
        score = base * 0.72 + gain + bonus + race + sustain
        active = (
            merit * 0.78
            + gain * 0.4
            + bonus
            + race
            + sustain * 0.65
            + final * (26 * np.minimum(7, energy) + 2 * safety)
        )

        # Deliberately vary the resolution of the buckets between profiles.
        codes = hand_codes(out)
        hand_key = ((codes * 4639 + 17) * codes).sum(1)
        family = ((world * 401 + hand_key) * 329 + buffs) * 311 + s[:, 61] * 17 + s[:, 62]
        family = family * 247 + s[:, 0] * 31 + s[:, 23]
        if self.index % 3 != 1:
            family = family * 101 + s[:, 10] * 9 + s[:, 11]
        fine = ((family * 197 + energy) * 301 + hp) * 4001 + boss + 4013 * cap
        if self.index % 2:
            fine = fine * 311 + block
        keys[:, 0] = fine
        return (
            score,
            active,
            incoming,
            np.column_stack([keys, family, buffs, strength, dex, reserve]),
        )

    def distinct(self, scores, keys, width):
        line = RecordedLines.distinct(scores, keys[:, 0], len(scores))
        if len(line) <= width:
            return line
        (
            _,
            world,
            state,
            hp,
            boss,
            gap,
            energy,
            _,
            potential,
            family,
            buffs,
            strength,
            dex,
            reserve,
        ) = keys[line].T
        score = scores[line]
        perturbed = score + self.rng.normal(0, self.noise, len(line))
        race = 0.18 * perturbed - boss + 13 * energy
        protect = 0.25 * perturbed + 5 * hp - np.minimum(gap, hp + 4) * 4 + 14 * energy
        stock = (
            perturbed * 0.4
            + 12 * energy
            + 16 * strength
            + 14 * dex
            + 0.65 * potential
            + 11 * (reserve != 0)
        )
        # A candidate can qualify by ordinary score or by leading a distinct group.
        rank = np.arange(len(score), dtype=float)
        for group, values, weight in (
            (family, score, 0.26),
            (world, perturbed, 0.91),
            (buffs, stock, 1.10),
            (state, protect, 1.15),
            (state, race, 1.20),
            (world, race, 0.90),
            (family, stock, 1.6),
            (family, protect, 1.3),
        ):
            at = RecordedLines.distinct(values, group, len(group))
            rank[at] = np.minimum(rank[at], weight * np.arange(len(at)))
        return line[np.sort(np.argsort(rank, kind="stable")[:width])]


def solve(job, *, wide=False):
    panel, source, path, low = job
    entry = study.entrance(source)
    states = path_states(entry, path, low)
    guide = reference(study.game, path, states)
    row = {"seed": source["seed"], "panel": panel, "low": low, "attempts": [], "actions": []}
    for index, (start, *_) in enumerate(PROFILES):
        offset = guide.turns[start][0]
        restore(study.game, states[offset].copy())
        beam = ResourceLines(study.game, guide, index)
        tail = beam.finish(turns=TURNS, first_turn=start)
        if beam.invalid or study.game.env.pool_live:
            raise ValueError("Incomplete resource search")
        row["attempts"].append([index, start, offset, beam.nodes, beam.last_turn, beam.nearest])
        if tail:
            moves = path[:offset] + tail
            if not replay(study.game, entry, moves, stage(wide))[0]:
                raise ValueError("Invalid resource victory")
            row["actions"] = moves
            break
        if beam.nearest < row.get("improved", low):
            row["nearest"] = path[:offset] + beam.near_path
            row["improved"] = beam.nearest
        if index == 0 and not retry(wide, low, beam.nearest):
            break
    return row


def run(job, *, wide=False, cache=None):
    """Preserve finished battles across interruptions and check every reused line."""
    if cache is None:
        return solve(job, wide=wide)
    key = json.dumps([job, stage(wide), TURNS, PROFILES, RETRY_HP], sort_keys=True).encode()
    tag = hashlib.sha256(key).hexdigest()[:20]
    dest = cache / f"{job[1]['seed']}-{tag}.json"
    if dest.is_file():
        from scripts.verify_watcher_resources import check

        row = json.loads(dest.read_text(encoding="utf8"))
        check(job, row, wide=wide)
        return row
    row = solve(job, wide=wide)
    store(dest, row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--wide", action="store_true", help="Search guided misses above 100 HP")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", type=Path, help="Resume from completed battles")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    dest = args.output or (ROOT if args.fresh else study.ROOT) / f"{stage(args.wide)}.jsonl.gz"
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    work = partial(run, wide=args.wide, cache=args.cache)
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(dest, pool.map(work, jobs(args.fresh, wide=args.wide)))


if __name__ == "__main__":
    main()
