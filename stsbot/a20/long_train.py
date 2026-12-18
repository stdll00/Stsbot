"""Timed CUDA PPO for separate A20H policies. Run with python -m stsbot.a20.long_train."""

import argparse
import ctypes
import json
import math
import os
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT
from torch.nn import functional as F

from ..cli import positive, seed_value
from .characters import SEARCH_CHARACTERS
from .environment import Runs
from .refinement import Refinement, RichEncoder
from .student import Choices, Student


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def awake():
    """Request system availability on this thread only, without keeping the display on."""
    if os.name != "nt":
        yield
        return
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    if not set_state(0x80000001):
        raise OSError("Could not request wakefulness")
    try:
        yield
    finally:
        set_state(0x80000000)


def dump(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def save(model, path):
    temp = path.with_suffix(".tmp")
    model.save(temp)
    temp.replace(path)


def returns(reward, done, value, bootstrap, gamma=0.997, lam=0.96):
    # The engine returns a fresh episode in the same step when a slot ends.
    adv = torch.empty_like(value)
    tail = 0
    for t in reversed(range(len(value))):
        tail = reward[t] - value[t] + gamma * (~done[t]) * (bootstrap + lam * tail)
        adv[t] = tail
        bootstrap = value[t]
    return adv, value + adv


def reward(step, schema, objective="progress"):
    def event(k):
        return step["events"][:, schema.col("events", k)].astype(np.float32)

    terminal = step["terminated"].astype(bool)
    heart = terminal & (step["ep_stats"][:, schema.col("ep_stats", "heart_killed")] > 0)
    if objective == "heart":
        lost_keys = terminal & (step["ep_stats"][:, schema.col("ep_stats", "forfeit_keys")] > 0)
        gain = (event("hp_healed") - event("hp_lost")) / 50
        gain += 0.018 * event("floor_delta") + 0.05 * event("combat_won")
        gain += 0.12 * event("elite_won") + 0.85 * event("boss_won")
        gain += 0.08 * event("relics_added") + 0.015 * event("cards_upgraded")
        gain += 8.0 * heart - 1.2 * (terminal & ~heart) - 2.0 * lost_keys
        return gain
    gain = (event("hp_healed") - event("hp_lost")) / 65
    gain += 0.05 * event("floor_delta") + 0.08 * event("combat_won")
    gain += 0.1 * event("elite_won") + 0.6 * event("boss_won")
    gain += 6.0 * heart - 0.8 * (terminal & ~heart)
    return gain


def device_batch(x, device):
    return Choices(*(v.to(device, non_blocking=True) for v in x))


class Trainer:
    def __init__(
        self,
        char,
        folder,
        seed,
        envs,
        threads,
        horizon,
        device="cuda",
        objective="progress",
        initial=None,
    ):
        self.objective = objective
        self.char = char
        self.folder = folder / char
        self.folder.mkdir(exist_ok=True, parents=True)
        self.horizon = horizon
        self.device = device
        self.envs = envs
        self.games = Runs(envs, seed, character=char, threads=threads)
        self.encode = RichEncoder(self.games.schema, char, True)
        self.warm_start = initial is not None
        source = (
            initial / char / "refined.npz"
            if initial
            else Path("models/a20") / char / "individual.npz"
        )
        self.model = Student.load(source, char)
        width = self.encode(self.games.observe()).state.shape[1]
        self.model.requires_grad_(False)
        if self.warm_start:
            if self.model.refine is None or self.model.refine.states != width:
                raise ValueError(f"Incompatible refinement checkpoint for {char}")
            self.model.refine.requires_grad_(True)
        else:
            self.model.refine = Refinement(width, self.model.dims[1])
        self.model.to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.refine.parameters(), lr=2e-4, eps=1e-5, fused=device == "cuda"
        )
        self.count = self.total = self.hearts = 0
        self.seconds = 0.0
        self.floors = []

    @torch.no_grad()
    def rollout(self):
        xs, picks, logp, values = [], [], [], []
        rewards = np.empty((self.horizon, self.envs), dtype=np.float32)
        done = np.empty_like(rewards, dtype=bool)
        games = self.games
        if np.any(games.env.episode_seeds() & np.uint64(EVAL_BIT)):
            raise RuntimeError("Evaluation seed in training stream")
        for t in range(self.horizon):
            x = device_batch(self.encode(games.observe()), self.device)
            logits, v = self.model(x)
            # Gumbel-max sampling over the legal columns only.
            pick = (logits - torch.empty_like(logits).exponential_().log()).argmax(1)
            lp = F.log_softmax(logits, 1).gather(1, pick[:, None]).squeeze(1)
            actions = x.actions.gather(1, pick[:, None]).squeeze(1).cpu().numpy()
            step = games.step(actions)
            rewards[t] = reward(step, games.schema, self.objective)
            done[t] = step["terminated"]
            for i in np.flatnonzero(done[t]):
                result = games.result(i)
                self.floors.append(result["floor"])
                self.hearts += result["heart_killed"]
                self.total += 1
            xs.append(x)
            picks.append(pick)
            logp.append(lp)
            values.append(v)
        _, boot = self.model(device_batch(self.encode(games.observe()), self.device))
        adv, targets = returns(
            torch.as_tensor(rewards, device=self.device),
            torch.as_tensor(done, device=self.device),
            torch.stack(values),
            boot,
        )
        x = Choices.cat(xs)
        sizes = (x.actions >= 0).sum(1)
        multi = sizes > 1
        adv = adv.flatten()
        if multi.any():
            active = adv[multi]
            adv = (adv - active.mean()) / (active.std(unbiased=False) + 1e-6)
        return x, sizes, torch.cat(picks), torch.cat(logp), adv.clamp(-6, 6), targets.flatten()

    def update(self, fraction):
        start = time.monotonic()
        x, sizes, pick, old, adv, targets = self.rollout()
        lr = 0.00005 + 0.00015 * (0.5 + 0.5 * math.cos(math.pi * fraction))
        if self.warm_start:
            lr *= 0.3
        self.optimizer.param_groups[0]["lr"] = lr
        stats = []
        for _ in range(4):
            # Keep large shops and card selections from padding every minibatch.
            order = torch.randperm(len(pick), device=self.device)
            groups = order[sizes[order].argsort(stable=True)].split(1024)
            widths = sizes[torch.stack([g[-1] for g in groups])].tolist()
            for k in torch.randperm(len(groups)).tolist():
                b, w = groups[k], widths[k]
                batch = Choices(x.state[b], x.moves[b, :w], x.ids[b, :w], x.actions[b, :w])
                logits, v = self.model(batch)
                lp = logits.log_softmax(1)
                entropy = -(lp.exp() * lp).sum(1)
                diff = lp.gather(1, pick[b, None]).squeeze(1) - old[b]
                ratio = diff.exp()
                objective = torch.minimum(adv[b] * ratio, adv[b] * ratio.clamp(0.85, 1.15))
                policy = -objective * (sizes[b] > 1)
                critic = F.smooth_l1_loss(v, targets[b], reduction="none")
                loss = (policy + 0.5 * critic - (0.008 - 0.005 * fraction) * entropy).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.refine.parameters(), 0.6)
                self.optimizer.step()
                stats.append(
                    torch.stack(
                        (
                            loss.detach(),
                            (ratio.detach() - 1 - diff.detach()).mean(),
                            entropy.detach().mean(),
                        )
                    )
                )
        loss, kl, entropy = torch.stack(stats).mean(0).tolist()
        if not np.isfinite([loss, kl, entropy]).all():
            raise ArithmeticError("Non-finite PPO update")
        self.seconds += time.monotonic() - start
        self.count += 1
        self.floors = self.floors[-512:]
        return {
            "time": stamp(),
            "character": self.char,
            "updates": self.count,
            "decisions": self.count * len(pick),
            "episodes": self.total,
            "hearts": self.hearts,
            "floor512": round(float(np.mean(self.floors)), 3) if self.floors else None,
            "loss": round(loss, 6),
            "kl": round(kl, 6),
            "entropy": round(entropy, 5),
            "lr": lr,
            "seconds": round(self.seconds, 2),
        }

    def checkpoint(self, metrics, number):
        name = f"step-{number:03d}.npz"
        save(self.model, self.folder / name)
        dump(self.folder / "latest.json", dict(metrics, checkpoint=name))
        with (self.folder / "checkpoints.jsonl").open("a") as f:
            print(json.dumps(dict(metrics, checkpoint=name)), file=f)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    folder = args.output
    folder.mkdir(exist_ok=False, parents=True)
    started = time.time()
    meta = {
        "start": stamp(),
        "started": started,
        "finish": started + args.seconds,
        "pid": os.getpid(),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    dump(folder / "job.json", meta)
    trainers = []
    for i, char in enumerate(args.characters):
        torch.manual_seed(args.seed + i)
        trainers.append(
            Trainer(
                char,
                folder,
                args.seed + i,
                args.envs,
                args.threads,
                args.horizon,
                objective=args.objective,
                initial=args.initial,
            )
        )
    step = 0
    with (folder / "progress.jsonl").open("a") as stream:
        while time.time() < meta["finish"]:
            step += 1
            for index, trainer in enumerate(trainers):
                # Divide the remaining wall budget evenly, including the last round.
                remaining = meta["finish"] - time.time()
                duration = min(args.interval, remaining / (len(trainers) - index))
                if duration <= 0:
                    break
                end = time.time() + duration
                while True:
                    fraction = min(1.0, (time.time() - started) / args.seconds)
                    metrics = trainer.update(fraction)
                    print(json.dumps(metrics), file=stream, flush=True)
                    if trainer.count == 1 or trainer.count % 10 == 0:
                        print(json.dumps(metrics), flush=True)
                        save(trainer.model, trainer.folder / "latest.npz")
                    if time.time() >= end:
                        break
                trainer.checkpoint(metrics, step)
    result = {
        t.char: json.loads((t.folder / "latest.json").read_text()) for t in trainers if t.count
    }
    if len(result) != len(trainers):
        raise RuntimeError("Increase --seconds to allow one update per character")
    dump(folder / "complete.json", {"end": stamp(), "results": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--initial",
        type=Path,
        help="Start a new optimizer from <dir>/<character>/refined.npz at 30% learning rate",
    )
    parser.add_argument(
        "--memory-fraction",
        type=float,
        help="Maximum fraction of GPU memory for PyTorch allocations in this process",
    )
    parser.add_argument("--seconds", type=positive, default=18000)
    parser.add_argument("--interval", type=positive, default=180)
    parser.add_argument("--seed", type=seed_value, default=733091)
    parser.add_argument("--envs", type=positive, default=512)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--horizon", type=positive, default=48)
    parser.add_argument("--objective", choices=("progress", "heart"), default="progress")
    parser.add_argument(
        "--characters", nargs="+", choices=SEARCH_CHARACTERS, default=SEARCH_CHARACTERS
    )
    args = parser.parse_args()
    if args.memory_fraction is not None and not 0 < args.memory_fraction <= 1:
        parser.error("Memory fraction must be in (0, 1]")
    if len(args.characters) != len(set(args.characters)):
        parser.error("Provide each character only once")
    if args.seed + len(args.characters) > 2**63:
        parser.error("Seed range exceeds the training seed limit")
    with awake():
        train(args)


if __name__ == "__main__":
    main()
