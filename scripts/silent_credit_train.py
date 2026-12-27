"""Collect matched reward branches for training or a separate held-out Silent audit."""

import argparse
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sts_env import eval_seed, replay_episodes, replay_games, train_seed
from sts_env._native import EnvEpisode

from scripts.model_versions import MODELS, V1_7_MODELS
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.keys import KeyGuard
from stsbot.a20.long_train import device_batch
from stsbot.a20.silent_assist import SilentAssist
from stsbot.a20.silent_credit import RewardView, recommend
from stsbot.a20.student import Student
from stsbot.cli import positive, seed_value

ROOT = Path("experiments/silent-credit")


class Simulator:
    """The shipped student plus its guide and key restrictions, without online search."""

    def __init__(self, args, seeds=None, *, current=False):
        self.game = Runs(
            len(seeds) if seeds is not None else args.batch,
            args.seed,
            seeds,
            "silent",
            threads=3,
            ascension=0,
        )
        self.guard = KeyGuard(self.game.schema)
        self.device = args.device
        current = current or seeds is None
        self.assist = SilentAssist(self.game.schema) if current else None
        models = MODELS if current else V1_7_MODELS
        self.actor = Student.load(models["silent"], "silent").to(self.device)
        self.encode = self.actor.encoder(self.game.schema)

    def infer(self, obs):
        x = device_batch(self.encode(obs), self.device)
        scores = self.actor(x)[0]
        return x.actions.gather(1, scores.argmax(1, keepdim=True)).flatten().cpu().numpy()

    def moves(self, active):
        obs = self.game.observe()
        moves = obs["mask"].argmax(1)
        if active.all():
            moves[:] = self.infer(obs)
        elif active.any():
            moves[active] = self.infer({k: v[active] for k, v in obs.items()})
        if self.assist is not None:
            for i in np.flatnonzero(active & self.assist.eligible(obs)):
                moves[i], _ = self.assist.choose(
                    {k: v[i] for k, v in obs.items()}, moves[i], "combined"
                )
        self.guard.correct(obs, active, moves, self.infer)
        return moves


@torch.inference_mode()
def parents(args):
    start = monotonic()
    with gzip.open(args.output / "parents.jsonl.gz", "wt", encoding="utf8") as f:
        for first in range(0, args.games, args.batch):
            seeds = [
                int(train_seed(args.seed, i, 0))
                for i in range(first, min(first + args.batch, args.games))
            ]
            sim = Simulator(args, seeds)
            active = np.ones(len(seeds), dtype=bool)
            plays = np.zeros((len(seeds), 3000), np.int32)
            rows = {}
            for t in range(plays.shape[1]):
                moves = sim.moves(active)
                plays[:, t] = moves
                ended = sim.game.step(moves)["terminated"].astype(bool)
                for i in np.flatnonzero(active & ended):
                    rows[i] = dict(
                        index=first + int(i),
                        game_seed=str(seeds[i]),
                        actions=plays[i, : t + 1].tolist(),
                        **sim.game.result(i),
                    )
                    active[i] = False
                if not active.any():
                    break
            if active.any():
                raise ValueError("Parent reached decision limit")
            for i in range(len(seeds)):
                print(json.dumps(rows[i], separators=(",", ":")), file=f)
            print(
                "parents",
                first + len(seeds),
                "clears",
                sum(r["act"] == 4 for r in rows.values()),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )


def forks(args, schema, view):
    """Sample decisions, never filtering on the subsequent outcome or the cards offered."""
    cfg = config_for("silent", ascension=0)
    with gzip.open(args.output / "parents.jsonl.gz", "rt", encoding="utf8") as data:
        for index, source in enumerate(map(json.loads, data)):
            if index % args.shards != args.shard:
                continue
            seed = int(source["game_seed"])
            if index != source["index"] or seed != train_seed(args.seed, index, 0):
                raise ValueError("Unexpected training seed")
            actions = source["actions"]
            n = len(actions)
            obs = schema.alloc_rows(n, tables=["mask", "scalars"])
            replay = replay_games(cfg, [seed], actions, [0, n], None, obs, num_threads=1)
            if replay["status"][0] or replay["t"][0] != n or not replay["terminated"][0]:
                raise ValueError("Invalid parent")
            state = obs["scalars"]
            points = np.flatnonzero(state[:, view.s["decision_kind"]] == view.reward)
            rng = np.random.default_rng(seed)
            selected = []
            for lo, hi, count in ((1, 16, 1), (17, 33, 2), (34, 49, 1)):
                valid = [int(t) for t in points if lo <= state[t, view.s["floor"]] <= hi]
                selected.extend(rng.choice(valid, min(len(valid), count), replace=False).tolist())
            parent = EnvEpisode(cfg, seed)
            pos = 0
            for t in sorted(selected):
                for a in actions[pos:t]:
                    if parent.step(a):
                        raise ValueError("Game ended before reward")
                pos = t
                row = view.describe(parent.observation(), 0)
                if row is None or actions[t] not in row["choices"]:
                    continue
                row.update(parent=index, step=t, prior=actions[t], worlds=[])
                seeds = [
                    train_seed(args.seed, index, 1 + t * args.repeats + k)
                    for k in range(args.repeats)
                ]
                yield from siblings(parent, row, seeds)


def siblings(parent, row, seeds):
    for seed in seeds:
        world = parent.copy()
        world.determinize(int(seed))
        results = [None] * len(row["choices"])
        row["worlds"].append({"seed": str(seed), "results": results})
        for j, choice in enumerate(row["choices"]):
            yield world, choice, row, results, j


def audit_forks(args, view):
    """Resample the first changed reward on each affected evaluation run, after fitting."""
    from scripts.silent_credit_eval import panel

    policy = json.loads((args.output / "policy.json").read_text(encoding="utf8"))
    before = panel(args.output, "live", 0, args.panel_seed, args.games, None)
    after = panel(args.output, "credit", 0, args.panel_seed, args.games, policy)
    cfg = config_for("silent", ascension=0)
    for i, (base, alt) in enumerate(zip(before, after, strict=True)):
        if not alt["interventions"]["cards"]:
            if base["actions"] != alt["actions"]:
                raise ValueError("Unexplained change")
            continue
        t, old, new, _ = alt["interventions"]["cards"][0]
        actions = base["actions"]
        if actions[:t] != alt["actions"][:t] or actions[t] != old or alt["actions"][t] != new:
            raise ValueError("Not a paired reward")
        parent = replay_episodes(
            cfg, [int(base["game_seed"])], actions, [0, len(actions)], [t], num_threads=1
        )[0][0]
        row = view.describe(parent.observation(), 0)
        if row is None or recommend(row, old, policy)[0] != new:
            raise ValueError("Reward rule does not match the recorded change")
        row.update(parent=i, step=t, prior=old, chosen=new, worlds=[])
        seeds = [eval_seed(args.seed, i * args.repeats + k) for k in range(args.repeats)]
        yield from siblings(parent, row, seeds)


@torch.inference_mode()
def branches(args):
    sim = Simulator(args)
    game = sim.game
    view = RewardView(game.schema)
    if args.task == "audit":
        stream = audit_forks(args, view)
        path = args.output / "audit.jsonl.gz"
    else:
        stream = forks(args, game.schema, view)
        path = args.output / f"branches-{args.shard}.jsonl.gz"
    simulate(sim, stream, path)


@torch.inference_mode()
def simulate(sim, stream, path):
    """Play a stream of matched alternatives, recycling slots as runs finish."""
    game = sim.game
    batch = len(game.observe()["mask"])
    slots = [None] * batch
    active = np.zeros(batch, bool)
    start = monotonic()
    rows = {}
    finished = steps = 0
    while True:
        # Score only existing continuations. New slots start with the specified reward.
        moves = sim.moves(active)
        for i in np.flatnonzero(~active):
            task = next(stream, None)
            if task is None:
                break
            world, choice, row, results, j = task
            rows[row["parent"], row["step"]] = row
            game.env.load_episode(i, world)
            slots[i] = results, j
            moves[i] = choice
            active[i] = True
        if not active.any():
            break
        steps += int(active.sum())
        ended = game.step(moves)["terminated"].astype(bool)
        for i in np.flatnonzero(active & ended):
            result = game.result(i)
            results, j = slots[i]
            results[j] = [result[k] for k in ("floor", "act", "outcome", "heart_killed")]
            active[i] = False
            finished += 1
            if finished % 512 == 0:
                print(
                    "branches",
                    finished,
                    "decisions",
                    steps,
                    "seconds",
                    round(monotonic() - start, 1),
                    flush=True,
                )
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf8") as output:
        for row in rows.values():
            if any(None in w["results"] for w in row["worlds"]):
                raise ValueError("Missing continuation")
            print(json.dumps(row, separators=(",", ":")), file=output)
    temp.replace(path)
    print("offers", len(rows), "branches", finished, "decisions", steps, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("parents", "branches", "audit"))
    parser.add_argument("--panel-seed", type=seed_value, default=681205)
    parser.add_argument("--repeats", type=positive)
    parser.add_argument("--shards", type=positive, default=2)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--games", type=positive)
    parser.add_argument("--batch", type=positive, default=256)
    parser.add_argument("--seed", type=seed_value)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    audit = args.task == "audit"
    args.games = args.games or (256 if audit else 512)
    args.repeats = args.repeats or (16 if audit else 1)
    if args.seed is None:
        args.seed = 681206 if audit else 681201
    if audit and args.seed == args.panel_seed:
        parser.error("Use a separate evaluation seed for repeated worlds")
    if not 0 <= args.shard < args.shards:
        parser.error("shard must be in 0..shards-1")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == "parents":
        parents(args)
    else:
        branches(args)


if __name__ == "__main__":
    main()
