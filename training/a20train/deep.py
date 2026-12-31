"""Whole runs from Neow with a trained network, every fight decided by stsbot's deep look-ahead.

The network plays the run and proposes the moves of a fight. The look-ahead plays each of them to the end of the
fight in resampled worlds, with stsbot's small model for the moves after it, and replaces the network's move only
when another does clearly better. Run it from the Stsbot checkout. The rules are those of `stsbot`, so a run may end
where `a20train.evaluate` would go on: a fight is lost after 30 turns. The files are those of `scripts.deep_battles`:
`a20train.clone` learns from them, `a20train.compare` and `scripts.deep_battles report` count them.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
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
from .evaluate import FINAL

MODELS = Path(__file__).parents[2] / "models/a20"
# Four times the worlds of other bosses: on 943 recorded entries of floor 50, the Heart was reached 121 times, not 83.
LATE = {"watcher": (32, 64)}


class Policy:
    def __init__(self, checkpoint, games, raw=False, search=True, late=None):
        character = games.character
        env = make_env(1, 1, character, 1)
        cpu = torch.device("cpu")
        self.net, tables, self.record = load_net(checkpoint, env, cpu, fast16(cpu), raw)
        if self.record["args"]["character"] != character:
            raise SystemExit(f"{checkpoint} plays {self.record['args']['character']}")
        self.net.eval()
        self.tables, self.games = with_mask(tables), games
        model = MODELS / character / "keyed.npz"
        self.deep = None
        if search:
            budget = replace(SETTINGS[character][0], late_worlds=late)
            self.deep = DeepBattles(games, Student.load(model, character), budget)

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


def strategy(search):
    return "network-deep" if search else "network"


def play(task):
    checkpoint, character, seed, indices, raw, search, late = task
    torch.set_num_threads(1)
    seeds = [int(eval_seed(seed, i)) for i in indices]
    games = Runs(len(indices), seed, seeds, character)
    policy = Policy(checkpoint, games, raw, search, late)
    rows = [
        {
            "character": character,
            "strategy": strategy(search),
            "seed": seed,
            "index": i,
            "game_seed": s,
        }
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


def finished(path, same):
    """The runs already in the file. A line cut short by a kill is dropped; another setup is refused."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf8")
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole, encoding="utf8")
    rows = [json.loads(x) for x in whole.splitlines()]
    for r in rows:
        for k, v in same.items():
            if r.get(k) != v:
                hint = "; go on with --late same" if k == "late" and k not in r else ""
                raise SystemExit(f"{path} holds runs with {k} {r.get(k)}, not {v}{hint}")
    return rows


def counts(text):
    """`32,64` as worlds per round. At least two in the first: a gain needs a standard error."""
    if text in ("auto", "same"):
        return None if text == "same" else text
    worlds = tuple(map(int, text.split(",")))
    if worlds[0] < 2 or min(worlds) < 1:
        raise ValueError(text)
    return worlds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--character", choices=SETTINGS, default="watcher")
    p.add_argument("--raw", action="store_true", help="the newest weights, not their average")
    p.add_argument("--no-search", action="store_true", help="the network alone, for comparison")
    p.add_argument(
        "--late",
        type=counts,
        default="auto",
        help="resampled worlds per round from floor 50 on, or `same` for as many as at other bosses "
        "(default: 32,64 for the Watcher, `same` for others)",
    )
    p.add_argument("--seed", type=int, default=88001)
    p.add_argument("--final", action="store_true", help=f"allow the reserved seed {FINAL}")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--runs", type=int, default=64)
    p.add_argument("--batch", type=int, default=4, help="runs a process plays side by side")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--output", type=Path, required=True, help="JSON lines; goes on if it exists")
    a = p.parse_args()
    if a.seed == FINAL and not a.final:
        raise SystemExit(f"Seed {FINAL} is kept for the last check: add --final")
    if a.output.suffix == ".gz":
        raise SystemExit("Write plain JSON lines; compress the file when it is complete")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    late = LATE.get(a.character) if a.late == "auto" else a.late
    late = None if a.no_search else late
    same = {
        "character": a.character,
        "strategy": strategy(not a.no_search),
        "seed": a.seed,
        "raw": a.raw,
        "late": list(late) if late else None,
        "checkpoint_sha256": hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
    }
    rows = finished(a.output, same)
    have = {r["index"] for r in rows}
    left = [i for i in range(a.start, a.start + a.runs) if i not in have]
    tasks = [
        (a.checkpoint, a.character, a.seed, left[k : k + a.batch], a.raw, not a.no_search, late)
        for k in range(0, len(left), a.batch)
    ]
    # Torch may hang in a forked process.
    spawn, failed = multiprocessing.get_context("spawn"), []
    with (
        ProcessPoolExecutor(a.workers, mp_context=spawn) as pool,
        open(a.output, "a", encoding="utf8") as f,
    ):
        jobs = {pool.submit(play, t): t[3] for t in tasks}
        for done in as_completed(jobs):
            if error := done.exception():  # keep the other batches: they are hours of play
                failed.append(jobs[done])
                print(f"Runs {jobs[done]} failed: {error!r}", flush=True)
                continue
            new = [r | same for r in done.result()]
            rows += new
            f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in new))
            f.flush()
            hearts = sum(r["heart_killed"] for r in rows)
            print(f"{len(rows)} runs, {hearts} Hearts", flush=True)
    if rows:
        print(summary(rows))
    if failed:
        raise SystemExit(f"{sum(map(len, failed))} runs are missing; the same command tries again")


if __name__ == "__main__":
    main()
