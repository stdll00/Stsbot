"""Continue each surviving Act 1 training branch through the City."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, train_seed

from scripts.defect_act1 import MODEL, finish
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.student import Student
from stsbot.cli import positive


def resume(
    batch,
    level,
    target,
    strategy,
    *,
    start_act=None,
    merged=False,
    beyond=False,
    pre_heart=False,
    spire_only=False,
    endgame=False,
):
    torch.set_num_threads(1)
    games = Runs(len(batch), 0, character="defect", ascension=level)
    episodes, _ = replay_episodes(
        config_for("defect", ascension=level),
        [r["game_seed"] for r in batch],
        [a for r in batch for a in r["actions"]],
        np.cumsum([0] + [len(r["actions"]) for r in batch]),
        None,
        num_threads=1,
    )
    expected = target if start_act is None else start_act
    act = games.schema.col("scalars", "act")
    rows = []
    for i, (episode, r) in enumerate(zip(episodes, batch, strict=True)):
        if episode is None or episode.observation()["scalars"][0, act] != expected:
            raise ValueError("Invalid prefix for continuation")
        games.env.load_episode(i, episode)
        for k, v in episode.observation().items():
            games.observe()[k][i] = v
        rows.append({"game_seed": r["game_seed"], "actions": []})
    model = Student.load(MODEL, "defect")
    policy = SmallPolicy(games, model, strategy)
    if merged:
        policy.defect.use_merged_policy()
    elif beyond:
        policy.defect.use_beyond_policy()
    elif pre_heart:
        policy.defect.use_pre_heart_policy()
    elif spire_only:
        policy.defect.use_spire_policy()
    elif endgame:
        policy.defect.use_endgame_policy()
    return finish(games, policy, rows, target=target)


def run(batch):
    result = resume(batch, 20, 2, "keys")
    return [dict(r, action=b["action"]) for b, r in zip(batch, result, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("experiments/defect-act1/credit.jsonl.gz")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--batch", type=positive, default=96)
    args = parser.parse_args()
    rows = []
    with gzip.open(args.input, "rt") as f:
        for r in map(json.loads, f):
            if r["game_seed"] != train_seed(r["seed"], 0, r["index"]) or r["ascension"] != 20:
                raise ValueError("Expected A20 training rows")
            for b in r["branches"]:
                if b["clear"]:
                    rows.append(
                        dict(b, game_seed=r["game_seed"], actions=r["actions"] + b["actions"])
                    )
    tasks = [rows[i : i + args.batch] for i in range(0, len(rows), args.batch)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = w = 0
    with ProcessPoolExecutor(args.workers) as pool, gzip.open(args.output, "wt") as f:
        for batch in pool.map(run, tasks):
            for row in batch:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                n += 1
                w += row["clear"]
            print(f"Reached Act 3: {w}/{n}", flush=True)


if __name__ == "__main__":
    main()
