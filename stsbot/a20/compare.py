"""Compare the transfer policy and the pinned Apotheosis policy on paired A20H seeds."""

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..cli import positive, seed_value
from . import heart, teacher
from .characters import DEFAULT, PROFILES

MODEL = Path("models/a20/transfer.npz")
ROOT = Path("runs/a20/teacher")
TEACHER = PROFILES[DEFAULT].teacher
DIGEST = teacher.MODEL_HASHES[TEACHER]["agent.npz"]


def _init(root, model):
    teacher._load(root, DEFAULT)
    heart._init(root, model, DEFAULT)


def choose(obs, _screen):
    legal = np.flatnonzero(obs["mask"])
    if len(legal) == 1:
        return int(legal[0])
    return int(teacher.net.greedy(obs, obs["mask"]))


def _pair(task):
    seed, index = task
    student = heart.run(seed, index, heart.select)
    expert = heart.run(seed, index, choose)
    for record in (student, expert):
        heart.replay(record)
    return student, expert


def play(folder, seed, start, episodes, workers, model=MODEL, root=ROOT):
    teacher.prepare(root)
    fingerprint = hashlib.sha256(model.read_bytes()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    tasks = ((seed, i) for i in range(start, start + episodes))
    with (
        ProcessPoolExecutor(
            max_workers=min(workers, episodes), initializer=_init, initargs=(root, model)
        ) as pool,
        (folder / f"student-{start}.jsonl").open("w") as student_file,
        (folder / f"teacher-{start}.jsonl").open("w") as teacher_file,
    ):
        for student, expert in pool.map(_pair, tasks):
            student["model_sha256"] = fingerprint
            expert["model_sha256"] = DIGEST
            print(json.dumps(student, separators=(",", ":")), file=student_file)
            print(json.dumps(expert, separators=(",", ":")), file=teacher_file)


def mcnemar(a, b):
    """Two-sided exact conditional test, using just the discordant pairs."""
    n = a + b
    term = total = 1
    for i in range(1, min(a, b) + 1):
        term = term * (n - i + 1) // i
        total += term
    return min(1.0, 2 * total / (1 << n))


def summary(rows, seed, start):
    n = len(rows)
    both = sum(r["student"] and r["teacher"] for r in rows)
    s = sum(r["student"] for r in rows)
    t = sum(r["teacher"] for r in rows)
    a, b = s - both, t - both
    p = mcnemar(a, b)
    interval = ""
    if a + b >= 30:
        # Each seed contributes -1, 0 or +1 to the paired difference.
        mean = (a - b) / n
        se = math.sqrt((a + b - n * mean**2) / (n * (n - 1)))
        lower, upper = 100 * (mean - 1.96 * se), 100 * (mean + 1.96 * se)
        interval = (
            f"対応のある差の 95% 信頼区間（正規近似）は {lower:+.2f}〜{upper:+.2f} ポイント。"
        )
    if p < 0.05:
        higher = "自作 AI" if s > t else "Apotheosis"
        conclusion = f"{higher} の心臓撃破率が有意に高かった。"
    else:
        conclusion = "心臓撃破率に統計的な有意差は確認できなかった。"
    return f"""## A20H アイアンクラッド・同一 {n:,} シードでの比較

{conclusion} 自作 AI と Apotheosis の差は **{100 * (s - t) / n:+.2f} ポイント**。{interval}

| 方策 | 心臓撃破 | 撃破率 |
| --- | ---: | ---: |
| 自作 AI（転移学習） | {s:,} / {n:,} | {s / n:.2%} |
| Apotheosis {TEACHER} | {t:,} / {n:,} | {t / n:.2%} |

自作 AI のみ勝利 {a:,}、Apotheosis のみ勝利 {b:,}、両方勝利 {both:,}、両方敗北 {n - both - a - b:,}。

正確 McNemar 検定（両側、5% 水準）で p = {p:.6g}。
両者とも探索なし。ネオーから開始し、Act 4 の心臓撃破を勝利とした。
評価シード {seed}、インデックス {start}〜{start + n - 1}。各ランを行動列から再生して検証。
"""


def report(folder, seed, start, episodes, model=MODEL):
    def records(prefix, path=None):
        return heart.read_records(
            folder.glob(f"{prefix}-*.jsonl"), path, seed, start, episodes, DEFAULT
        )

    students = records("student", model)
    experts = records("teacher")
    if experts[0]["model_sha256"] != DIGEST:
        raise ValueError("Wrong Apotheosis checkpoint")
    rows = []
    for s, t in zip(students, experts, strict=True):
        rows.append(
            {
                "index": s["index"],
                "game_seed": s["game_seed"],
                "student": s["heart_killed"],
                "teacher": t["heart_killed"],
                "student_floor": s["floor"],
                "teacher_floor": t["floor"],
                "student_last": s["last_encounter"],
                "teacher_last": t["last_encounter"],
            }
        )
    if len({r["game_seed"] for r in rows}) != episodes:
        raise ValueError("Duplicate game seeds")
    with (folder / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = summary(rows, seed, start)
    (folder / "report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["play", "report"])
    parser.add_argument("--folder", type=Path, default=Path("runs/paired"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--seed", type=seed_value, default=2026)
    parser.add_argument("--start", type=seed_value, default=10000)
    parser.add_argument("--episodes", type=positive, required=True)
    parser.add_argument("--workers", type=positive, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    common = args.folder, args.seed, args.start, args.episodes
    if args.command == "play":
        play(*common, args.workers, args.model)
    else:
        report(*common, args.model)


if __name__ == "__main__":
    main()
