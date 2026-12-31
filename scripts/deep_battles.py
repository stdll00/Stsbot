"""Compare fights decided by --strategy deep with the previous policy on the same A20H starts."""

import argparse
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from stsbot.a20.compare import mcnemar
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.heart import terminal_result
from stsbot.a20.student import Student
from stsbot.cli import positive, seed_value

MODELS = Path("models/a20")
# Final floor needed to have reached each stage.
STAGES = (
    ("第1幕突破", 17),
    ("第2幕ボス到達", 33),
    ("第3幕進出", 34),
    ("第3幕ボス到達", 50),
    ("連戦の2戦目", 51),
    ("第4幕進出", 52),
    ("盾と矛", 55),
    ("心臓", 56),
)


def player(games, model, side):
    if side == "deep":
        return SmallPolicy(games, model, "deep")
    if games.character == "watcher":
        return SmallPolicy(games, model, "keys")
    # The same card, route and Act 4 choices that deep keeps outside of its fights.
    policy = SmallPolicy(games, model, "defect-act1")
    policy.defect.use_endgame_policy()
    return policy


def play(task):
    character, side, seed, indices = task
    torch.set_num_threads(1)
    path = MODELS / character / "keyed.npz"
    model = Student.load(path, character)
    seeds = [int(eval_seed(seed, i)) for i in indices]
    games = Runs(len(indices), seed, seeds, character)
    policy = player(games, model, side)
    rows = [
        {
            "character": character,
            "strategy": side,
            "seed": seed,
            "index": i,
            "game_seed": s,
            "actions": [],
        }
        for i, s in zip(indices, seeds, strict=True)
    ]
    active = np.ones(len(rows), dtype=bool)
    clock = time.process_time()
    for _ in range(CONFIG["decision_cap"]):
        state = games.observe()["scalars"].copy()
        actions = policy.actions(active)[0]
        result = games.step(actions)
        for i in np.flatnonzero(active):
            rows[i]["actions"].append(int(actions[i]))
        for i in np.flatnonzero(active & (result["terminated"] > 0)):
            rows[i].update(terminal_result(games, i, state[i], result))
            active[i] = False
        if not active.any():
            break
    else:
        raise RuntimeError("Did not finish all games")
    seconds = (time.process_time() - clock) / len(rows)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return [dict(r, model_sha256=fingerprint, cpu_seconds=round(seconds, 2)) for r in rows]


def play_into(folder, task):
    """Play one batch into a file of its own, unless it is there or the folder holds a file STOP."""
    path = folder / f"{task[3][0]:06d}.jsonl"
    if path.exists() or (folder / "STOP").exists():
        return []
    rows = play(task)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf8"
    )
    os.replace(temp, path)
    return rows


def read(path):
    """Accept shards of one side, in any order. Rows need index, game_seed, floor and Heart."""
    files = sorted(path.glob("*.jsonl*")) if path.is_dir() else [path]
    rows = {}
    for file in files:
        with (gzip.open if file.suffix == ".gz" else open)(file, "rt", encoding="utf8") as f:
            for r in map(json.loads, f):
                key = r["index"]
                if key in rows:
                    raise ValueError(f"Duplicate index {key} in {file}")
                rows[key] = r
    if not rows:
        raise ValueError(f"No runs in {path}")
    return rows


def compare(before, after):
    """Reached before, reached after, gained, lost and the exact test for every stage."""
    if before.keys() != after.keys():
        raise ValueError("The two sides played different starts")
    for i, r in before.items():
        if str(r["game_seed"]) != str(after[i]["game_seed"]):
            raise ValueError(f"Different game seed at index {i}")
    checks = [(name, lambda r, goal=goal: r["floor"] >= goal) for name, goal in STAGES]
    checks.append(("心臓撃破", lambda r: bool(r["heart_killed"])))
    table = []
    for name, reached in checks:
        a = np.array([reached(before[i]) for i in before])
        b = np.array([reached(after[i]) for i in before])
        gain, loss = int((b & ~a).sum()), int((a & ~b).sum())
        table.append((name, int(a.sum()), int(b.sum()), gain, loss, mcnemar(gain, loss)))
    return table


def report(before, after):
    lines = [
        f"{len(before):,}ラン、同じ開始で比較。",
        "",
        "| 到達点 | 先読みなし | 深い先読み | 獲得 | 喪失 | p |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, a, b, gain, loss, p in compare(before, after):
        lines.append(f"| {name} | {a:,} | {b:,} | {gain:,} | {loss:,} | {p:.2g} |")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("play")
    run.add_argument("--character", choices=("defect", "watcher"), required=True)
    run.add_argument("--side", choices=("base", "deep"), required=True)
    run.add_argument("--seed", type=seed_value, required=True)
    run.add_argument("--start", type=seed_value, default=0)
    run.add_argument("--episodes", type=positive, default=64)
    run.add_argument("--batch", type=positive, default=4)
    run.add_argument("--workers", type=positive, default=1)
    run.add_argument(
        "--output",
        type=Path,
        required=True,
        help="a new .jsonl or .jsonl.gz file, or a folder: one file per batch, and the same command goes on",
    )
    show = commands.add_parser("report")
    show.add_argument("before", type=Path, help="JSONL file or folder of shards")
    show.add_argument("after", type=Path)
    args = cli.parse_args()
    if args.command == "report":
        print(report(read(args.before), read(args.after)))
        return
    indices = range(args.start, args.start + args.episodes)
    tasks = [
        (args.character, args.side, args.seed, indices[k : k + args.batch])
        for k in range(0, len(indices), args.batch)
    ]
    seconds = []
    if not args.output.name.endswith((".jsonl", ".jsonl.gz")):
        args.output.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(partial(play_into, args.output), tasks):
                seconds += [r["cpu_seconds"] for r in rows]
        there = sum((args.output / f"{t[3][0]:06d}.jsonl").exists() for t in tasks)
        print(f"{there * args.batch} of {len(indices)} runs, {len(seconds)} of them new")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opened = gzip.open if args.output.suffix == ".gz" else open
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        opened(args.output, "xt", encoding="utf8") as f,
    ):
        for rows in pool.map(play, tasks):
            for r in rows:
                print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
                seconds.append(r["cpu_seconds"])
            print(f"{len(seconds)}/{len(indices)}", flush=True)
    print(f"{np.mean(seconds):.1f} CPU seconds per run")


if __name__ == "__main__":
    main()
