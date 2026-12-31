"""Whole runs from Neow with a trained network, every fight decided by stsbot's deep look-ahead.

The network plays the run and proposes the moves of a fight. The look-ahead plays each of them to the end of the
fight in resampled worlds, with stsbot's small model for the moves after it, and replaces the network's move only
when another does clearly better. Run it from the Stsbot checkout. The files are those of `scripts.deep_battles`:
`a20train.clone` learns from them, `a20train.compare` and `scripts.deep_battles report` count them.
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sts_env import eval_seed

from stsbot.a20.deep import SETTINGS, DeepBattles
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.heart import terminal_result
from stsbot.a20.student import Student

from .common import fast16, likeliest, load_net, make_env, masked, summary, to_device, with_mask

MODELS = Path(__file__).parents[2] / "models/a20"


class Policy:
    def __init__(self, checkpoint, games, raw=False, search=True):
        character = games.character
        env = make_env(1, 1, character, 1)
        cpu = torch.device("cpu")
        self.net, tables, self.record = load_net(checkpoint, env, cpu, fast16(cpu), raw)
        if self.record["args"]["character"] != character:
            raise SystemExit(f"{checkpoint} plays {self.record['args']['character']}")
        self.net.eval()
        self.tables, self.games = with_mask(tables), games
        model = MODELS / character / "keyed.npz"
        self.deep = DeepBattles(games, Student.load(model, character)) if search else None

    @torch.inference_mode()
    def actions(self, active):
        obs = self.games.observe()
        mask = obs["mask"]
        chosen = mask.argmax(1).astype(np.int64)
        logits = torch.full(mask.shape, -1e9)
        ask = np.flatnonzero(active & (mask.sum(1) > 1))
        if len(ask):
            x = to_device(obs, self.tables, ask, torch.device("cpu"))
            logits[ask] = masked(self.net(x)[0], x["mask"])
            chosen[ask] = likeliest(logits[ask]).numpy()
            if self.deep:
                legal = np.where(mask > 0, np.arange(mask.shape[1]), -1)
                choices = SimpleNamespace(actions=torch.from_numpy(legal))
                self.deep.apply(obs, active, chosen, choices, logits)
        return chosen


def play(task):
    checkpoint, character, seed, indices, raw, search = task
    torch.set_num_threads(1)
    seeds = [int(eval_seed(seed, i)) for i in indices]
    games = Runs(len(indices), seed, seeds, character)
    policy = Policy(checkpoint, games, raw, search)
    strategy = "network-deep" if search else "network"
    rows = [
        {"character": character, "strategy": strategy, "seed": seed, "index": i, "game_seed": s}
        | {"actions": []}
        for i, s in zip(indices, seeds, strict=True)
    ]
    active = np.ones(len(rows), bool)
    for _ in range(CONFIG["decision_cap"]):
        state = games.observe()["scalars"].copy()
        actions = policy.actions(active)
        result = games.step(actions)
        for i in np.flatnonzero(active):
            rows[i]["actions"].append(int(actions[i]))
        for i in np.flatnonzero(active & (result["terminated"] > 0)):
            rows[i].update(terminal_result(games, i, state[i], result))
            active[i] = False
        if not active.any():
            return rows
    raise RuntimeError("Did not finish all games")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--character", choices=SETTINGS, default="watcher")
    p.add_argument("--raw", action="store_true", help="the newest weights, not their average")
    p.add_argument("--no-search", action="store_true", help="the network alone, for comparison")
    p.add_argument("--seed", type=int, default=88001)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--runs", type=int, default=64)
    p.add_argument("--batch", type=int, default=4, help="runs a process plays side by side")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--output", type=Path, required=True, help="JSON lines; goes on if it exists")
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.output.exists():
        rows = [json.loads(x) for x in a.output.read_text(encoding="utf8").splitlines()]
    have = {r["index"] for r in rows}
    left = [i for i in range(a.start, a.start + a.runs) if i not in have]
    tasks = [
        (a.checkpoint, a.character, a.seed, left[k : k + a.batch], a.raw, not a.no_search)
        for k in range(0, len(left), a.batch)
    ]
    # Torch may hang in a forked process.
    spawn = multiprocessing.get_context("spawn")
    with (
        ProcessPoolExecutor(a.workers, mp_context=spawn) as pool,
        open(a.output, "a", encoding="utf8") as f,
    ):
        for done in as_completed([pool.submit(play, t) for t in tasks]):
            new = done.result()
            rows += new
            f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in new)
            f.flush()
            hearts = sum(r["heart_killed"] for r in rows)
            print(f"{len(rows)} runs, {hearts} Hearts", flush=True)
    print(summary(rows))


if __name__ == "__main__":
    main()
