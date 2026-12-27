"""Compare public Watcher Heart openings and retrospective winning lines at fixed HP."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, replay_games

from scripts.watcher_archive import primary
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20 import heart
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.keys import KeyGuard
from stsbot.a20.review import restore
from stsbot.a20.spear import SpearSearch

HERO = "watcher"
MODEL = Path("models/a20/watcher/keyed.npz")
ROOT = Path("runs/watcher-lines")
N = 408


def pulse_policy(game):
    """Watcher's keyed student with the Act IV survival and end-turn checks."""
    search = SpearSearch(game)
    guard = KeyGuard(game.schema)

    def choose(obs, screen):
        move = search.protect(obs, guard.choose(obs, screen, heart.select))
        return search.reconsider(obs, move)

    return choose


def setup():
    global game, pulse, s, enemy_hp
    torch.set_num_threads(1)
    heart._init(None, MODEL, HERO)
    game = Runs(1, 2026, character=HERO)
    pulse = pulse_policy(game)
    s = {col.name: col.offset for col in game.schema["scalars"].columns}
    enemy_hp = game.schema.col("monsters", "hp")


def entrance(row):
    moves = np.asarray(row["baseline"], dtype=np.int32)
    args = config_for(HERO), [int(row["seed"])], moves, [0, len(moves)]
    view = game.schema.alloc_rows(len(moves), tables=["mask", "scalars"])
    result = replay_games(*args, None, view, num_threads=1)
    if (
        result["status"][0]
        or result["truncated"][0]
        or not result["terminated"][0]
        or result["t"][0] != len(moves)
    ):
        raise ValueError("Incomplete source game")
    at = np.flatnonzero(view["scalars"][:, s["floor"]] == 56)
    if not len(at):
        return None
    start = int(at[0])
    episodes, _ = replay_episodes(*args, [start], num_threads=1)
    ep = episodes[0]
    state = ep.observation()["scalars"][0]
    if state[s["turn"]] != 1 or not np.array_equal(state, view["scalars"][start]):
        raise ValueError("Different Heart entrance")
    return ep


def play(ep, *, public=False, prefix=(), later=False, planner=None):
    """Evaluate from the same entrance. Only offline witness checks supply a prefix."""
    restore(game, ep)
    started = time.perf_counter()
    actions = []
    beam = planner or (HeartBeam(game, "deep") if public or later else None)
    hp4 = boss4 = None
    calls = fallback = 0
    while True:
        obs = {k: v[0] for k, v in game.observe().items()}
        state = obs["scalars"]
        turn = int(state[s["turn"]])
        if state[s["floor"]] != 56 or state[s["obs_overflow"]]:
            raise ValueError("Incomplete Heart observation")
        if turn >= 4 and hp4 is None:
            hp4 = int(state[s["hp"]])
            boss4 = int(obs["monsters"][:, enemy_hp].sum())
            if prefix and len(actions) != len(prefix):
                raise ValueError("Recorded path crossed turn four")
        move = None
        if len(actions) < len(prefix):
            move = prefix[len(actions)]
        elif prefix and hp4 is None:
            raise ValueError("Recorded path ended before turn four")
        elif (public and 1 <= turn <= 3) or (later and turn >= 4):
            beam.turns = 4 - turn if turn <= 3 else 2
            move = beam.choose()
            calls += 1
            fallback += int(move is None)
        if move is None:
            move = pulse(obs, int(state[s["decision_kind"]]))
        if not obs["mask"][move]:
            raise ValueError("Illegal action")
        actions.append(int(move))
        if game.step([int(move)])["terminated"][0]:
            result = game.result(0)
            return actions, {
                "win": result["heart_killed"],
                "hp4": hp4,
                "boss4": boss4,
                "end_turn": turn,
                "end_hp": result["hp"],
                "seconds": round(time.perf_counter() - started, 4),
                "nodes": beam.nodes if beam else 0,
                "calls": calls,
                "fallback": fallback,
            }


@torch.inference_mode()
def compare(job):
    row, width, carry, count = job
    ep = entrance(row)
    if ep is None:
        return None
    seed = str(row["seed"])
    control, a = play(ep)
    policy, b = play(ep, public=True)
    best, info = (policy, b) if b["win"] and not a["win"] else (control, a)
    found = "policy" if best is policy else "control"
    lines = []
    restore(game, ep)
    beam = RecordedLines(game, width=width, carry=carry)
    start = time.perf_counter()
    paths = beam.trace(count)
    for index, path in enumerate(paths):
        if info["win"]:
            break
        moves, c = play(ep, prefix=path)
        lines.append(dict(c, opening=path, moves=moves))
        if c["win"]:
            best, info, found = moves, c, f"recorded-{index + 1}"
    return {
        "seed": seed,
        "index": row["index"],
        "hp": int(ep.observation()["scalars"][0, s["hp"]]),
        "control": control,
        "policy": policy,
        "best": best,
        "stats": {"control": a, "policy": b, "best": info},
        "source": found,
        "lines": lines,
        "paths": len(paths),
        "width": width,
        "carry": carry,
        "count": count,
        "offline_nodes": beam.nodes,
        "invalid": beam.invalid,
        "offline_seconds": round(time.perf_counter() - start, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--carry", type=int, default=12)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument(
        "--limit", type=int, help="Smoke test on this many archived floor-55 starts"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "rows.jsonl.gz")
    args = parser.parse_args()
    if min(args.workers, args.width, args.carry, args.count) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Expected positive budgets")
    if args.limit is not None and args.output == ROOT / "rows.jsonl.gz":
        parser.error("Use a different --output for smoke tests")
    rows = list(primary())
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    wins = np.zeros(3, dtype=int)
    n = 0
    started = time.perf_counter()
    jobs = [(r, args.width, args.carry, args.count) for r in rows[: args.limit]]
    with ProcessPoolExecutor(args.workers, initializer=setup) as pool, gzip.open(tmp, "wt") as f:
        for r in pool.map(compare, jobs):
            if r is None:
                continue
            n += 1
            print(json.dumps(r, separators=(",", ":")), file=f)
            wins += [v["win"] for v in r["stats"].values()]
            if n % 16 == 0 or args.limit is not None:
                f.flush()
                print(n, wins.tolist(), round(time.perf_counter() - started, 1), flush=True)
    if args.limit is None and n != N:
        raise ValueError(f"Expected {N} entrances, got {n}")
    tmp.replace(path)
    print("finished", n, wins.tolist(), time.perf_counter() - started)


if __name__ == "__main__":
    main()
