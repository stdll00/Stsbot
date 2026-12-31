"""Teach a network from recorded games before it plays its own: the recorded moves, and how each run paid off.

The records are JSON lines with a seed, the action list, the last floor and whether the Heart fell. The files of
`scripts.deep_battles play` work as they are. Many machines can share the work through a20train.team.
"""

import argparse
import copy
import gzip
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games

from .common import (
    ARCHS,
    CHARACTERS,
    build,
    device_of,
    fast16,
    load_public,
    make_env,
    masked,
    save,
    to_device,
    with_mask,
)
from .team import Member
from .train import CROSSED

# The environment that played the records: stsbot's A20H settings.
RECORDED = {
    "illegal": "raise", "decision_cap": 3000, "turn_cap": 30, "stall_turns": 20, "turn_stall_plays": 15,
    "stall_best": True, "revive_turn_cap": 50, "caps_lose": True,
}  # fmt: skip
RECORDED_STS = {
    "episode": "run", "neow_fraction": 1.0, "neow_ascension": 20, "final_act": True, "content": "exact",
    "free_kill": True, "gold_escrow": True, "auto_claim_potions": True, "deck_select_no_potions": True,
    "afterstate_nodes": True,
}  # fmt: skip


def config(character):
    return {**RECORDED, "sts": {**RECORDED_STS, "character": character}}


def read(path):
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as f:
        for line in f:
            r = json.loads(line)
            yield {
                "index": r["index"],
                "seed": r["game_seed"] if "game_seed" in r else r["seed"],
                "moves": r["actions"] if "actions" in r else r["moves"],
                "floor": r["floor"],
                "heart": r["heart_killed"] if "heart_killed" in r else r["heart"],
            }


class Games:
    """Endless shuffled rows from the records, a few dozen runs at a time."""

    def __init__(self, files, schema, tables, character, rng, runs=48, held=0.04):
        self.files, self.schema, self.tables, self.rng, self.n = files, schema, tables, rng, runs
        self.config = config(character)
        self.c = lambda name: schema.col("scalars", name)
        self.held, self.passes = held, 0
        self.stream = self.records()

    def records(self):
        while True:
            for f in self.rng.permutation(self.files):
                rows = list(read(f))
                for i in self.rng.permutation(len(rows)):
                    if hash_index(rows[i]["index"]) >= self.held:
                        yield rows[i]
            self.passes += 1

    def replay(self, runs):
        moves = np.concatenate([np.asarray(r["moves"], np.int32) for r in runs])
        ends = np.cumsum([0] + [len(r["moves"]) for r in runs])
        obs = self.schema.alloc_rows(len(moves), tables=self.tables)
        out = replay_games(self.config, [int(r["seed"]) for r in runs], moves, ends, None, obs)
        if (out["status"] != 0).any():
            raise SystemExit("A record does not replay on this engine")
        value = np.zeros(len(moves), np.float32)
        for r, a, b in zip(runs, ends, ends[1:]):
            value[a:b] = self.returns(obs["scalars"][a:b], r)
        keep = np.flatnonzero(obs["mask"].sum(1) > 1)
        return obs, moves, value, keep

    def returns(
        self,
        x,
        run,
        floor_weight=0.02,
        key_weight=0.05,
        heart_weight=3.0,
        hp_weight=0.3,
        gamma=0.9995,
    ):
        """The rewards of a20train.train with its default weights, summed to the end of the run."""
        f0 = x[:, self.c("floor")].astype(np.float32)
        f1 = np.append(f0[1:], np.float32(max(run["floor"], f0[-1])))
        r = floor_weight * (f1 - f0)
        for f, bonus in CROSSED.items():
            r += bonus * ((f0 < f) & (f1 >= f))
        r[-1] += heart_weight * run["heart"]
        keys = (
            x[:, [self.c(f"{k}_key") for k in ("ruby", "emerald", "sapphire")]]
            .sum(1)
            .astype(np.float32)
        )
        r[:-1] += key_weight * np.maximum(keys[1:] - keys[:-1], 0)
        psi = (hp_weight * x[:, self.c("hp")] / np.maximum(x[:, self.c("max_hp")], 1)).astype(
            np.float32
        )
        r += np.append(psi[1:], np.float32(0)) - psi
        total, out = 0.0, np.zeros_like(r)
        for t in reversed(range(len(r))):
            total = out[t] = r[t] + gamma * total
        return out

    def block(self):
        return self.replay([next(self.stream) for _ in range(self.n)])


def hash_index(i):
    return ((int(i) * 2654435761) % 2**32) / 2**32


class Cloner:
    def __init__(self, a):
        self.a, self.device = a, device_of(a.device)
        self.rng = np.random.default_rng(a.seed + 7919 * a.member)
        torch.manual_seed(a.seed + a.member)
        env = make_env(1, 1, a.character, 1)
        self.net, self.tables = build(a.arch, env, fast16(self.device))
        if a.init:
            load_public(self.net, a.init)
        self.net.to(self.device)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.keep = with_mask(self.tables)
        files = sorted(str(p) for p in Path(a.records).glob(a.pattern))
        if not files:
            raise SystemExit("No records")
        mine = files[a.member % a.members :: a.members] or files
        self.games = Games(mine, env.schema(), self.keep, a.character, self.rng)
        self.decisions = self.updates = self.errors = self.team_round = 0
        self.last = {"entropy": 0, "kl": 0, "explained": 0}
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=a.lr, weight_decay=0.01, eps=1e-6)
        self.team = Member(self) if a.team else None

    def report(self):
        return {"neow": {}, "practice": {}, **self.last}

    def losses(self, obs, moves, value, rows):
        x = to_device(obs, self.keep, rows, self.device)
        logits, v = self.net(x)
        p = torch.log_softmax(masked(logits, x["mask"]), -1)
        y = torch.from_numpy(moves[rows]).long().to(self.device)
        target = torch.from_numpy(value[rows]).to(self.device)
        ce = -p.gather(1, y[:, None])[:, 0]
        fit = torch.nn.functional.huber_loss(v.float(), target, reduction="none", delta=5.0)
        return ce, fit, (p.argmax(1) == y).float(), target

    def run(self):
        a, begin, t0, seen, stop = self.a, time.time(), time.time(), 0, []
        signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
        sums = np.zeros(3)
        while (
            not stop
            and self.decisions < a.decisions
            and (not a.hours or time.time() - begin < a.hours * 3600)
        ):
            obs, moves, value, keep = self.games.block()
            for rows in np.array_split(
                self.rng.permutation(keep), max(1, round(len(keep) / a.batch))
            ):
                for g in self.opt.param_groups:
                    g["lr"] = (
                        a.lr
                        * min(1.0, (self.updates + 1) / 200)
                        * (1 - 0.9 * min(1.0, self.decisions / a.decisions))
                    )
                self.net.train()
                ce, fit, hit, _ = self.losses(obs, moves, value, np.sort(rows))
                self.opt.zero_grad(set_to_none=True)
                (ce.mean() + a.value_weight * fit.mean()).backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                n = len(rows)
                self.updates += 1
                self.decisions += n * (1 if not self.team else 0)
                seen += n
                sums = 0.98 * sums + 0.02 * np.array(
                    [float(ce.detach().mean()), float(fit.detach().mean()), float(hit.mean())]
                )
                self.last = dict(zip(("entropy", "kl", "explained"), map(float, sums)))
                now = time.time()
                if self.updates % a.print_every == 0:
                    print(
                        f"{self.updates} {seen:,} {n / (now - t0):.0f}/s ce {sums[0]:.3f} value {sums[1]:.3f} same move {sums[2]:.3f} passes {self.games.passes}",
                        flush=True,
                    )
                if self.team:
                    self.team.after(n, now - t0)
                t0 = time.time()
                if stop:
                    break
        self.write(a.output)

    def write(self, path):
        args = {"arch": self.a.arch, "character": self.a.character, "init": "clone"}
        net = {k: v.cpu() for k, v in self.net.state_dict().items()}
        save(
            path,
            {
                "round": 0,
                "decisions": 0,
                "updates": self.updates,
                "net": net,
                "ema": net,
                "until": 0.0,
                "args": args,
            },
        )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", help="folder of recorded games")
    p.add_argument("--pattern", default="*.jsonl.gz")
    p.add_argument("--output", default="clone.pt")
    p.add_argument("--arch", choices=ARCHS, default="t128")
    p.add_argument("--character", choices=CHARACTERS, default="watcher")
    p.add_argument("--init", default="")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--value-weight", type=float, default=0.25)
    p.add_argument("--decisions", type=int, default=10_000_000)
    p.add_argument("--hours", type=float, default=0)
    p.add_argument("--members", type=int, default=1, help="how many machines share the files")
    p.add_argument("--team", default="")
    p.add_argument("--member", type=int, default=0)
    p.add_argument("--slot", type=int, default=600)
    p.add_argument("--margin", type=float, default=10)
    p.add_argument("--patience", type=float, default=120)
    p.add_argument("--print-every", type=int, default=50)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seed", type=int, default=1)
    return p


if __name__ == "__main__":
    Cloner(parser().parse_args()).run()
