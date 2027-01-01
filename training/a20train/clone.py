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
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games

from .common import (
    ARCHS,
    CHARACTERS,
    build,
    claim_gpu,
    device_of,
    fast16,
    fast_bias,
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
            found = False
            for f in self.rng.permutation(self.files):
                rows = list(read(f))
                for i in self.rng.permutation(len(rows)):
                    if hash_index(rows[i]["index"]) >= self.held:
                        found = True
                        yield rows[i]
            if not found:
                raise SystemExit("No recorded runs to learn from")
            self.passes += 1

    def kept(self, runs):
        """Some of the runs that are never learned from."""
        rows = (r for f in self.files for r in read(f) if hash_index(r["index"]) < self.held)
        return list(islice(rows, runs))

    def replay(self, runs):
        moves = np.concatenate([np.asarray(r["moves"], np.int32) for r in runs])
        ends = np.cumsum([0] + [len(r["moves"]) for r in runs])
        obs = self.schema.alloc_rows(len(moves), tables=self.tables)
        out = replay_games(self.config, [int(r["seed"]) for r in runs], moves, ends, None, obs)
        if (out["status"] != 0).any():
            raise SystemExit("A record does not replay on this engine")
        value = np.zeros(len(moves), np.float32)
        real = obs["mask"].sum(1) > 1
        won = out["outcome"] == self.schema.enums["outcome"].index("VICTORY")
        for r, w, a, b in zip(runs, won, ends, ends[1:]):
            value[a:b] = self.returns(obs["scalars"][a:b], real[a:b], r, w)
        keep = np.flatnonzero(real)
        return obs, moves, value, keep

    def returns(
        self,
        x,
        real,
        run,
        won,
        floor_weight=0.02,
        key_weight=0.05,
        heart_weight=3.0,
        hp_weight=0.3,
        gamma=0.9995,
    ):
        """What a20train.train pays with its default weights, summed to the end of the run.

        As there, only the decisions count for the discount, not the moves that were forced.
        """
        f0 = x[:, self.c("floor")].astype(np.float32)
        f1 = np.append(f0[1:], np.float32(max(run["floor"], f0[-1])))
        r = floor_weight * (f1 - f0)
        for f, bonus in CROSSED.items():
            r += bonus * ((f0 < f) & (f1 >= f))
        # A victory without the keys ends on the last Act 3 floor: it did beat that boss.
        r[-1] += CROSSED[52] * (won and f1[-1] < 52) + heart_weight * run["heart"]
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
        total, later, out = 0.0, False, np.zeros_like(r)
        for t in reversed(range(len(r))):
            total = out[t] = r[t] + (gamma if later else 1.0) * total
            later = real[t]
        return out

    def block(self):
        return self.replay([next(self.stream) for _ in range(self.n)])

    def blocks(self, batch):
        """Endless blocks with the order to learn them in. The next one is replayed while this one is learned."""

        def make():
            obs, moves, value, keep = self.block()
            order = self.rng.permutation(keep)
            return obs, moves, value, np.array_split(order, max(1, round(len(keep) / batch)))

        with ThreadPoolExecutor(1) as pool:  # the engine and NumPy let go of Python while they work
            ready = pool.submit(make)
            while True:
                block = ready.result()
                ready = pool.submit(make)
                yield block
                del block  # free it before the next one is taken


def hash_index(i):
    return ((int(i) * 2654435761) % 2**32) / 2**32


class Cloner:
    def __init__(self, a):
        self.a, self.device = a, device_of(a.device)
        # A team member that is started again must not learn the same games again.
        again = [int(time.time())] if a.team else []
        self.rng = np.random.default_rng([a.seed, a.member, *again])
        self.exam_rng = np.random.default_rng([a.seed, a.member, 1])  # the other one is a thread's
        torch.manual_seed(a.seed + a.member)
        env = make_env(1, 1, a.character, 1)
        self.net, self.tables = build(a.arch, env, fast16(self.device))
        if a.init:
            load_public(self.net, a.init)
        if self.device.type == "cuda":
            fast_bias()
        self.net.to(self.device)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.keep = with_mask(self.tables)
        files = sorted(str(p) for p in Path(a.records).glob(a.pattern))
        if not files:
            raise SystemExit("No records")
        mine = files[a.member % a.members :: a.members] or files
        self.games = Games(mine, env.schema(), self.keep, a.character, self.rng)
        self.examined = None
        self.decisions = self.updates = self.errors = self.team_round = 0
        self.last = {"entropy": 0.0, "kl": 0.0, "explained": 0.0}
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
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

    @torch.no_grad()
    def exam(self, runs=24, rows=2048):
        """How often the network picks the recorded move in runs it never learned from."""
        if self.examined is None:
            kept = self.games.kept(runs)
            if not kept:
                return None
            obs, moves, value, keep = self.games.replay(kept)
            keep = np.sort(self.exam_rng.choice(keep, min(rows, len(keep)), replace=False))
            obs = {k: v[keep] for k, v in obs.items()}
            self.examined = obs, moves[keep], value[keep]
        obs, moves, value = self.examined
        self.net.eval()
        hits = [
            self.losses(obs, moves, value, b)[2]
            for b in np.array_split(np.arange(len(moves)), max(1, len(moves) // 512))
        ]
        return float(torch.cat(hits).mean())

    def run(self):
        a, begin, t0, seen, stop = self.a, time.time(), time.time(), 0, []

        def end(number, _):  # finish this update, save, end; a second signal ends at once
            stop.append(1)
            signal.signal(number, signal.SIG_DFL)

        signal.signal(signal.SIGTERM, end)
        signal.signal(signal.SIGINT, end)
        sums, saved, first = np.zeros(3), begin, self.updates
        blocks = self.games.blocks(a.batch)
        while (
            not stop
            and self.decisions < a.decisions
            and (not a.hours or time.time() - begin < a.hours * 3600)
        ):
            obs = moves = value = None  # free the last block before the next one is taken
            obs, moves, value, batches = next(blocks)
            for rows in batches:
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
                mean = sums / (1 - 0.98 ** (self.updates - first))
                self.last = dict(zip(("entropy", "kl", "explained"), map(float, mean)))
                now = time.time()
                if self.updates % a.print_every == 0:
                    print(
                        f"{self.updates} {seen:,} {n / (now - t0):.0f}/s ce {mean[0]:.3f} value {mean[1]:.3f} "
                        f"same move {mean[2]:.3f} passes {self.games.passes}",
                        flush=True,
                    )
                if self.updates % a.exam_every == 0:
                    score = self.exam()
                    if score is not None:
                        print(f"EXAM same move {score:.3f} in runs kept out", flush=True)
                if time.time() - saved > a.save_minutes * 60:
                    self.write(a.output)
                    saved = time.time()
                if self.team:
                    self.team.after(n, now - t0)
                t0 = time.time()
                if stop:
                    break
        blocks.close()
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
    p.add_argument("--exam-every", type=int, default=1000)
    p.add_argument("--save-minutes", type=float, default=10)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seed", type=int, default=1)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    card = claim_gpu(a.device)  # held until the program ends
    Cloner(a).run()
