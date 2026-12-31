"""Play fixed, disjoint Watcher starts. Select the Heart cohort solely at floor 56."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.seed_audit import read_rows
from scripts.watcher_lines import HERO, MODEL
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.keys import KeyGuard
from stsbot.a20.long_train import device_batch
from stsbot.a20.student import Student

PLAN = Path("experiments/watcher-fresh/plan.json")
ROOT = Path("runs/watcher-fresh")


def seeds_for(plan):
    if min(plan["n"], plan["block"], plan["width"], plan["threads"]) < 1:
        raise ValueError("Expected positive panel sizes")
    seeds = [int(eval_seed(int(plan["master"]), i)) for i in range(plan["n"])]
    if len(set(seeds)) != plan["n"]:
        raise ValueError("Duplicate start")
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != plan["model_sha256"]:
        raise ValueError("Different Watcher model")
    return seeds


def check_terminal(reached, floor, outcome, killed):
    """A victory on floor 52 can end Act III without killing the Heart."""
    if (
        bool(reached) != (floor in (56, 57))
        or bool(killed) != (floor == 57)
        or (killed and outcome != "VICTORY")
        or (outcome == "VICTORY" and floor not in (52, 57))
    ):
        raise ValueError(f"Inconsistent terminal floor: {reached=} {floor=} {outcome=} {killed=}")


@torch.inference_mode()
def generate(
    plan,
    device,
    seeds,
    start,
    *,
    character=HERO,
    model_path=MODEL,
    training_guard=None,
    progress=None,
):
    """Keep every start. Only dedicated training streams may add turn search."""
    if training_guard and (plan.get("split") != "train" or plan.get("seed_stream") != "train"):
        raise ValueError("A training guard cannot modify an evaluation stream")
    size = len(seeds)
    width = min(size, plan["width"])
    game = Runs(width, 2026, seeds[:width], character=character, threads=plan["threads"])
    model = Student.load(model_path, character).to(device)
    model.eval()
    encode = model.encoder(game.schema)
    guard = KeyGuard(game.schema)
    extra = training_guard(game) if training_guard else None
    floor = game.schema.col("scalars", "floor")

    def infer(view):
        batch = device_batch(encode(view), device)
        return (
            batch.actions.gather(1, model(batch)[0].argmax(1, keepdim=True)).flatten().cpu().numpy()
        )

    positions = np.arange(width)
    lengths = np.zeros(width, dtype=np.int32)
    reached = np.zeros(width, dtype=bool)
    moves = np.empty((width, CONFIG["decision_cap"]), dtype=np.int32)
    n = 0
    if progress is not None:
        for row in progress.restore(game, positions, lengths, moves, reached, extra):
            n += 1
            yield row
    for i, pos in enumerate(positions):
        if pos < size:
            game.env.set_seed_queue(i, seeds[pos + width :: width])
    while (active := positions < size).any():
        obs = game.observe()
        reached |= obs["scalars"][:, floor] == 56
        actions = obs["mask"].argmax(1)
        view = obs if active.all() else {k: v[active] for k, v in obs.items()}
        actions[active] = infer(view)
        guard.correct(obs, active, actions, infer)
        if extra is not None:
            extra.correct(obs, active, actions)
        moves[active, lengths[active]] = actions[active]
        lengths += active
        done = game.step(actions)["terminated"] > 0
        for i in np.flatnonzero(active & done):
            index = int(positions[i])
            result = game.result(i)
            check_terminal(reached[i], result["floor"], result["outcome"], result["heart_killed"])
            row = {
                "index": start + index,
                "floor": result["floor"],
                "outcome": result["outcome"],
                "steps": int(lengths[i]),
            }
            if reached[i]:
                row.update(seed=str(seeds[index]), baseline=moves[i, : lengths[i]].tolist())
            elif result["outcome"] == "VICTORY":
                # Retain the non-Heart victory for an independent replay of the distinction.
                row["act3"] = moves[i, : lengths[i]].tolist()
            if extra is not None:
                row.update(extra.cost(i))
            if progress is not None:
                progress.finished.append(row)
            yield row
            n += 1
            positions[i] += width
            lengths[i] = 0
            reached[i] = False
        if done.any():
            queued = np.flatnonzero(active & done & (positions < size))
            current = game.env.episode_seeds()
            if any(int(current[j]) != seeds[positions[j]] for j in queued):
                raise ValueError("Seed drift in engine queue")
        if progress is not None:
            progress.checkpoint(game, positions, lengths, moves, reached, extra)
    if n != size:
        raise ValueError("Incomplete cohort")


def save(rows, path):
    temporary = path.with_suffix(".partial")
    with gzip.open(temporary, "wt") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)
    temporary.replace(path)


def block_tag(plan, device):
    return hashlib.sha256(json.dumps([plan, device], sort_keys=True).encode()).hexdigest()[:20]


def play(plan, device, output):
    seeds = seeds_for(plan)
    started = time.perf_counter()
    # Restart at complete block boundaries only, using the same seed queues and batch shape.
    tag = block_tag(plan, device)
    cache = output.parent / ("blocks-" + tag)
    cache.mkdir(exist_ok=True, parents=True)
    blocks = []
    for start in range(0, len(seeds), plan["block"]):
        group = seeds[start : start + plan["block"]]
        path = cache / f"{start:06d}.jsonl.gz"
        if not path.exists():
            rows = []
            for row in generate(plan, device, group, start):
                rows.append(row)
                if len(rows) % 1024 == 0:
                    print(start + len(rows), round(time.perf_counter() - started, 1), flush=True)
            rows.sort(key=lambda r: r["index"])
            save(rows, path)
        indices = [r["index"] for r in read_rows(path)]
        if indices != list(range(start, start + len(group))):
            raise ValueError("Missing index in generated cohort")
        blocks.append(path)
    save((r for path in blocks for r in read_rows(path)), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=ROOT / "runs.jsonl.gz")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf8"))
    torch.set_num_threads(1)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    play(plan, device, args.output)


if __name__ == "__main__":
    main()
