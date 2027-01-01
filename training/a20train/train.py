"""PPO on whole A20H runs, with a share of the games started at late boss fights."""

import argparse
import copy
import json
import os
import shutil
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes

from .common import (
    ARCHS,
    CHARACTERS,
    Greedy,
    build,
    claim_gpu,
    device_of,
    fast16,
    fast_bias,
    load,
    load_public,
    make_env,
    masked,
    replace,
    save,
    summary,
    to_device,
    with_mask,
)
from .snapshots import FLOORS, Store
from .team import Member

# What a run is paid for beyond its floors. The later the hurdle, the more it is worth.
CROSSED = {17: 0.1, 34: 0.3, 51: 0.5, 52: 0.5, 56: 1.0}
ACTS = (16, 33, 52)  # the last floors of the first three acts: Act 3 has two bosses at A20
WEIGHTS = {16: 1, 33: 3, 50: 3, 51: 2, 55: 2, 56: 2}


class Rewards:
    def __init__(self, schema, args):
        c = lambda name: schema.col("scalars", name)
        self.floor, self.hp, self.max_hp = c("floor"), c("hp"), c("max_hp")
        self.keys = [c(f"{k}_key") for k in ("ruby", "emerald", "sapphire")]
        s = lambda name: schema.col("ep_stats", name)
        self.end_floor, self.heart, self.outcome = s("floor"), s("heart_killed"), s("outcome")
        self.victory = schema.enums["outcome"].index("VICTORY")
        self.a = args

    def potential(self, x):
        return self.a.hp_weight * x[:, self.hp] / np.maximum(x[:, self.max_hp], 1)

    def __call__(self, before, after, done, stats):
        """before, after: scalars around the action; after a done, `after` is the next game's."""
        won = done & (stats[:, self.outcome] == self.victory)
        f0 = before[:, self.floor]
        f1 = np.where(done, np.maximum(stats[:, self.end_floor], f0), after[:, self.floor])
        r = self.a.floor_weight * (f1 - f0).astype(np.float32)
        for f, bonus in CROSSED.items():
            r += self.a.boss_weight * bonus * ((f0 < f) & (f1 >= f))
        # A victory without the keys ends on the last Act 3 floor: it did beat that boss.
        r += self.a.boss_weight * CROSSED[52] * (won & (f1 < 52))
        r += self.a.heart_weight * (done & (stats[:, self.heart] > 0))
        gained = after[:, self.keys].sum(1) - before[:, self.keys].sum(1)
        r += self.a.key_weight * np.where(done, 0, np.maximum(gained, 0))
        r += np.where(done, 0, self.potential(after)) - self.potential(before)
        return r.astype(np.float32)


def advantages(rewards, done, real, values, last, gamma, lam):
    """GAE over the rows the network decided. Rewards of forced moves go to the decision before."""
    adv = np.zeros_like(values)
    next_v, next_a = last.copy(), np.zeros_like(last)
    pending = np.zeros_like(last)
    for t in reversed(range(len(rewards))):
        go = ~done[t]
        r = rewards[t] + pending * go
        next_v, next_a = next_v * go, next_a * go
        a = r + gamma * next_v - values[t] + gamma * lam * next_a
        adv[t] = np.where(real[t], a, 0)
        next_v = np.where(real[t], values[t], next_v)
        next_a = np.where(real[t], a, next_a)
        pending = np.where(real[t], 0, r)
    return adv


def memory():
    """Gigabytes this process holds, where the system says (Linux); else 0."""
    try:
        return (
            int(Path("/proc/self/statm").read_text().split()[1])
            * os.sysconf("SC_PAGE_SIZE")
            / 2**30
        )
    except (OSError, AttributeError, ValueError):
        return 0.0


def scaled(adv, choice, floor=None):
    """Advantages of the decisions with mean 0 and spread 1, over all of them or within each act.

    The fights late in a run are paid ten times more than the first ones. On one scale for all,
    what is learned about the early floors drowns in the noise of the late ones.
    """
    out = (adv - adv[choice].mean()) / (adv[choice].std() + 1e-6)
    if floor is None:
        return out
    act = sum((floor > f).long() for f in ACTS)
    for k in act.unique():
        here = act == k
        some = adv[here & choice]
        if len(some) > 32:  # with fewer, their own scale is a guess: they keep the common one
            out[here] = (adv[here] - some.mean()) / (some.std() + 1e-6)
    return out


def passes(cost, batch, budget):
    """Split a batch for the GPU by length, each pass within `budget`, padding included.

    The gradient of a batch is a sum over its rows, so any split gives the same one. Rows of one
    length waste no padding, and short ones go many at a time: fewer passes, each a few thousand
    calls from Python to the GPU, whatever its size.
    """
    order = batch[cost[batch].argsort(descending=True)]
    most, parts, at = cost[order].tolist(), [], 0
    while at < len(order):
        size = max(1, int(budget // most[at]))
        parts.append(order[at : at + size])
        at += size
    return parts


class Trainer:
    def __init__(self, args):
        self.a = args
        self.device = device_of(args.device)
        self.dir = Path(args.output)
        self.dir.mkdir(parents=True, exist_ok=True)
        resumed = (
            load(self.dir / "last.pt", self.device)
            if args.resume and (self.dir / "last.pt").exists()
            else None
        )
        if resumed:
            resumed["args"].setdefault("sharpen", 1.0)
            for k in ("arch", "character", "init", "sharpen"):
                if resumed["args"][k] != getattr(args, k):
                    raise SystemExit(
                        f"--{k} differs from the run being resumed: {resumed['args'][k]}"
                    )
        self.decisions = resumed["decisions"] if resumed else 0
        self.updates = resumed["updates"] if resumed else 0
        # Every start of the program plays fresh games: seeds never repeat within a run.
        seed = args.seed * 1_000_003 + self.updates
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env = make_env(args.envs, seed, args.character, args.threads)
        self.schema = self.env.schema()
        amp = fast16(self.device)
        self.net, self.tables = build(args.arch, self.env, amp)
        if args.init and not resumed:
            if args.init.endswith(".pt"):
                self.net.load_state_dict(self.known(args.init))
            else:
                load_public(self.net, args.init)
        if args.fast and self.device.type == "cuda":
            fast_bias()
        if args.buckets and hasattr(self.net, "buckets"):
            self.net.buckets = args.buckets
        self.net.to(self.device)
        self.keep = with_mask(self.tables)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.anchor = None
        if args.anchor:
            self.anchor = copy.deepcopy(self.net).eval().requires_grad_(False)
            self.anchor.load_state_dict(self.known(args.anchor))
        params = self.net.parameters()
        if args.value_lr:  # the last layers of the value learn from much clearer targets
            named = list(self.net.named_parameters())
            params = [
                {"params": [p for k, p in named if not k.startswith("v.")]},
                {"params": [p for k, p in named if k.startswith("v.")]},
            ]
        self.opt = torch.optim.AdamW(
            params,
            lr=args.lr,
            eps=1e-5,
            weight_decay=0.01,
            fused=self.device.type == "cuda" or None,
        )
        if resumed:
            self.net.load_state_dict(resumed["net"])
            self.ema.load_state_dict(resumed["ema"])
            if len(resumed["opt"]["param_groups"]) == len(self.opt.param_groups):
                self.opt.load_state_dict(resumed["opt"])
            else:
                print("--value-lr was added or dropped: the optimizer starts afresh", flush=True)
        starts = self.dir / "starts.json.gz"
        self.store = Store(
            args.character,
            args.starts,
            starts if args.resume and starts.exists() else None,
            own_share=args.own_share,
        )
        if args.decks:
            local = self.dir / "decks.jsonl"  # read again for every game: keep it on this machine
            shutil.copyfile(args.decks, local)
            self.store.deck_starts(local.resolve())
        self.reward = Rewards(self.schema, args)
        n = args.envs
        self.ring = self.env.alloc_ring(T=args.steps + 1)
        self.env.reset()
        self.practice = np.zeros(
            n, int
        )  # the floor a practice game started on, 0 for a run from Neow
        self.label = [""] * n
        self.drawn = [None] * n
        self.actions = [[] for _ in range(n)]
        self.seeds = np.array(self.env.episode_seeds(), dtype=np.uint64)
        self.stored = [set() for _ in range(n)]
        self.runs = deque(maxlen=2000)
        self.drills = {}
        self.fresh, self.fresh_drills = [], []
        self.errors = 0
        self.played = False
        self.team_round = 0
        self.team = Member(self) if args.team else None
        if self.team and resumed:
            self.team.go_on(resumed)
        back = self.restore() if args.resume else set()
        for i in range(n):
            if i not in back:
                self.start(i, 0)

    def known(self, path):
        """The weights of a checkpoint of ours, values included."""
        record = load(path, "cpu")
        for k in ("arch", "character"):
            if record["args"][k] != getattr(self.a, k):
                raise SystemExit(f"{path} was trained with --{k} {record['args'][k]}")
        return record["net"]

    def restore(self):
        """Go on with the runs from Neow that were under way: restarting them all would hide late floors."""
        path = self.dir / "games.json"
        if not path.exists():
            return set()
        games = json.loads(path.read_text(encoding="utf8"))[: self.a.envs]
        lengths = np.cumsum([0] + [len(g[1]) for g in games])
        flat = np.array([x for g in games for x in g[1]], np.int32)
        episodes, _ = replay_episodes(
            self.store.config, [int(g[0]) for g in games], flat, lengths, None
        )
        back = set()
        for i, (episode, (seed, actions, stored)) in enumerate(zip(episodes, games)):
            if episode is not None:
                self.put(i, episode, 0)
                self.seeds[i], self.actions[i], self.stored[i] = int(seed), actions, set(stored)
                back.add(i)
        return back

    def put(self, i, episode, slot):
        self.env.load_episode(i, episode)
        for k, v in episode.observation().items():
            if k in self.ring:
                self.ring[k][slot, i] = v

    def start(self, i, slot):
        """Env i has a new game in `slot`. Swap in a practice start while their share is short."""
        self.practice[i], self.drawn[i] = 0, None
        self.actions[i] = []
        self.stored[i] = set()
        if (self.practice > 0).sum() < self.a.practice * self.a.envs:
            given = self.store.decks and self.rng.random() < self.a.deck_share
            if given:
                self.put(i, self.store.draw_deck(self.rng), slot)
                self.practice[i] = self.ring["scalars"][slot, i, self.reward.floor]
            else:
                drawn = self.store.draw(self.rng, WEIGHTS)
                if drawn:
                    self.practice[i], episode, self.drawn[i] = drawn
                    self.put(i, episode, slot)
            self.label[i] = f"{'deck' if given else ''}{self.practice[i]}"

    def remember(self, slot):
        """Keep the first fight decision on late floors of runs from Neow as new practice starts."""
        x = self.ring["scalars"][slot]
        floors = x[:, self.reward.floor]
        at = (
            (self.practice == 0)
            & np.isin(floors, FLOORS)
            & (x[:, self.schema.col("scalars", "turn")] > 0)
        )
        for i in np.flatnonzero(at):
            f = int(floors[i])
            if f not in self.stored[i]:
                self.stored[i].add(f)
                self.store.add(f, int(self.seeds[i]), self.actions[i])

    @torch.no_grad()
    def collect(self):
        a, ring = self.a, self.ring
        T, n = a.steps, a.envs
        act = np.zeros((T, n), np.int64)
        logp, values, rewards = (np.zeros((T, n), np.float32) for _ in range(3))
        done, real = np.zeros((T, n), bool), np.zeros((T, n), bool)
        self.net.eval()
        lengths = []
        if self.played:  # the last states of the rollout before are the first of this one
            for k in ring:
                ring[k][0] = ring[k][T]
        self.played = True
        for t in range(T):
            self.remember(t)
            mask = ring["mask"][t]
            real[t] = mask.sum(1) > 1
            if t == 0:  # these states close the rollout before: their values must be learned too
                real[t] = True
            choice = mask.argmax(1).astype(np.int32)
            rows = np.flatnonzero(real[t])
            if len(rows):
                x = to_device({k: ring[k][t] for k in self.keep}, self.keep, rows, self.device)
                logits, v = self.net(x)
                lengths.append(getattr(self.net, "last_lengths", None))
                p = torch.log_softmax(masked(logits * a.sharpen, x["mask"]), -1)
                u = torch.rand_like(p).clamp_(1e-9, 1 - 1e-7)
                c = (p - torch.log(-torch.log(u))).argmax(-1)
                choice[rows] = c.cpu().numpy()
                logp[t, rows] = p.gather(1, c[:, None])[:, 0].cpu().numpy()
                values[t, rows] = v.float().cpu().numpy()
            act[t] = choice
            for i in range(n):
                if not self.practice[i]:
                    self.actions[i].append(int(choice[i]))
            self.env.step(choice, out_slot=t + 1)
            done[t] = (ring["terminated"][t + 1] > 0) | (ring["truncated"][t + 1] > 0)
            self.errors += int((ring["truncated"][t + 1] > 0).sum())
            stats = ring["ep_stats"][t + 1]
            rewards[t] = self.reward(ring["scalars"][t], ring["scalars"][t + 1], done[t], stats)
            if done[t].any():
                over = np.flatnonzero(done[t])
                for i in over:
                    floor, heart = (
                        int(stats[i, self.reward.end_floor]),
                        int(stats[i, self.reward.heart]),
                    )
                    if self.practice[i]:
                        # From the rest site that opens Act 4, the first hurdle is Shield and Spear.
                        past = 55 if self.practice[i] == 53 else self.practice[i]
                        won = floor > past or stats[i, self.reward.outcome] == self.reward.victory
                        self.drills.setdefault(self.label[i], deque(maxlen=500)).append(bool(won))
                        self.fresh_drills.append((self.label[i], bool(won), heart))
                        if self.drawn[i]:
                            self.store.note(self.drawn[i], won)
                    else:
                        self.runs.append({"floor": floor, "heart_killed": heart})
                        self.fresh.append(self.runs[-1])
                seeds = self.env.episode_seeds()
                for i in over:
                    self.seeds[i] = seeds[i]
                    self.start(i, t + 1)
        x = to_device({k: ring[k][T] for k in self.keep}, self.keep, np.arange(n), self.device)
        last = self.net(x)[1].float().cpu().numpy()
        adv = advantages(rewards, done, real, values, last, a.gamma, a.lam)
        # Tokens of every row that was asked, in the order `update` takes them. The MLP has none.
        self.length = None if lengths[0] is None else torch.cat(lengths)
        return act, logp, adv, adv + values, real

    def splitter(self, n):
        """How `update` cuts a batch into passes that fit the card."""
        a, length = self.a, self.length
        if length is None or len(length) != n or not a.fast:
            return lambda net, batch: batch.split(a.micro)
        # Memory by row: most of it grows with the tokens, the attention's biases with their square.
        cost = length + length.float() ** 2 / 500
        # What a pass of `micro` mixed rows takes: the network pads each of its buckets by itself.
        k = max(1, min(self.net.buckets, a.micro // self.net.min_bucket))
        most = [part.max() for part in cost.sort().values.tensor_split(k) if len(part)]
        budget = a.micro * float(torch.stack(most).mean())

        def split(net, batch):
            buckets, net.buckets = net.buckets, 1  # one length already
            try:
                yield from passes(cost, batch, budget)
            finally:
                net.buckets = buckets

        return split

    def update(self, act, logp, adv, returns, real):
        a, d = self.a, self.device
        rows = np.flatnonzero(real.reshape(-1))
        flat = {k: self.ring[k][: a.steps].reshape(-1, *self.ring[k].shape[2:]) for k in self.keep}
        data = to_device(flat, self.keep, rows, d)
        pick = lambda v: torch.from_numpy(v.reshape(-1)[rows]).to(d)
        act, logp, adv, returns = pick(act), pick(logp), pick(adv), pick(returns)
        choice = data["mask"].sum(1) > 1
        split = self.splitter(len(rows))
        norm = scaled(adv, choice, data["scalars"][:, self.reward.floor] if a.scale_acts else None)
        first = None
        if self.anchor is not None:
            with torch.no_grad():
                first = torch.empty(data["mask"].shape, device=d)
                for part in split(self.anchor, torch.arange(len(rows), device=d)):
                    x = {k: v[part] for k, v in data.items()}
                    first[part] = torch.log_softmax(
                        masked(self.anchor(x)[0] * a.sharpen, x["mask"]), -1
                    )
        taught = bool(a.anchor) or (bool(a.init) and not a.init.endswith(".pt"))
        warm = taught and (self.team_round < a.warm_rounds if a.team else self.updates < a.warmup)
        for name, p in self.net.named_parameters():
            p.requires_grad_(name.startswith("v.") or not warm)
        done = min(1.0, self.decisions / a.decisions)
        for g, lr in zip(self.opt.param_groups, (a.lr, a.value_lr)):
            g["lr"] = lr * (1 - 0.9 * done) * min(1.0, (self.updates + 1) / 10)
        self.net.train()
        sums, count, stop, steps = torch.zeros(5, device=d), 0, False, 0
        n = len(rows)
        size = min(a.batch, n)
        for _ in range(a.epochs):
            order = torch.randperm(n, device=d)
            for batch in order.tensor_split(max(1, round(n / size))):
                self.opt.zero_grad(set_to_none=True)
                kl_batch = 0.0
                for part in split(self.net, batch):
                    obs = {k: v[part] for k, v in data.items()}
                    logits, v = self.net(obs)
                    p = torch.log_softmax(masked(logits * a.sharpen, obs["mask"]), -1)
                    new = p.gather(1, act[part][:, None])[:, 0]
                    diff = new - logp[part]
                    ratio = diff.exp()
                    gain = torch.minimum(
                        ratio * norm[part], ratio.clamp(1 - a.clip, 1 + a.clip) * norm[part]
                    )
                    entropy = -(p.exp() * p).masked_fill(obs["mask"] == 0, 0).sum(-1)
                    v_loss = torch.nn.functional.huber_loss(
                        v.float(), returns[part], reduction="none", delta=5.0
                    )
                    loss = a.value_weight * v_loss
                    if not warm:
                        loss = loss - gain - a.entropy * entropy
                        if first is not None:
                            away = (first[part].exp() * (first[part] - p)).masked_fill(
                                obs["mask"] == 0, 0
                            )
                            loss = loss + a.anchor_weight * away.sum(-1)
                    (loss.sum() / len(batch)).backward()
                    with torch.no_grad():
                        kl = (ratio - 1 - diff).sum()
                        kl_batch += kl
                        clipped = ((ratio - 1).abs() > a.clip).float().sum()
                        sums += torch.stack([-gain.sum(), v_loss.sum(), entropy.sum(), kl, clipped])
                    count += len(part)
                grad = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                if not torch.isfinite(grad):
                    raise RuntimeError(f"Gradient is {float(grad)} at update {self.updates}")
                if not warm and float(kl_batch) / len(batch) > 1.5 * a.target_kl:
                    stop = True  # the policy has already moved far enough from the one that played
                    break
                self.opt.step()
                steps += 1
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(self.ema.parameters()), list(self.net.parameters()), 1 - a.ema
                    )
                    for e, b in zip(self.ema.buffers(), self.net.buffers()):
                        e.copy_(b)
            if stop:
                break
        spread = float(returns.var())
        old = float((returns - (returns - adv)).var())
        s = (sums / count).tolist()
        return {
            "policy_loss": s[0], "value_loss": s[1], "entropy": s[2], "kl": s[3], "clipped": s[4],
            "explained": 1 - old / max(spread, 1e-9), "return": float(returns.mean()),
            "stopped": stop, "steps": steps, "warmup": warm, "rows": n,
        }  # fmt: skip

    def checkpoint(self, name="last.pt"):
        save(
            self.dir / name,
            {
                "net": self.net.state_dict(),
                "ema": self.ema.state_dict(),
                "opt": self.opt.state_dict(),
                "args": {
                    k: v if v is None else str(v) if isinstance(v, Path) else v
                    for k, v in vars(self.a).items()
                },
                "decisions": self.decisions,
                "updates": self.updates,
                "team": [self.team.round, self.team.mine] if self.team else [-1, 0],
            },
        )
        if name == "last.pt":
            self.store.write(self.dir / "starts.json.gz")
            rows = [
                [str(int(self.seeds[i])), self.actions[i], sorted(self.stored[i])]
                for i in range(self.a.envs)
                if not self.practice[i]
            ]
            temp = self.dir / "games.tmp"
            temp.write_text(json.dumps(rows), encoding="utf8")
            replace(temp, self.dir / "games.json")

    def log(self, row):
        with open(self.dir / "log.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(row) + "\n")

    def report(self):
        """Counts since the last report, for the team's log."""
        neow = summary(self.fresh) if self.fresh else {}
        neow.pop("mean_floor", None)
        if self.fresh:
            neow["floors"] = sum(r["floor"] for r in self.fresh)
        practice = {}
        for f, won, heart in self.fresh_drills:
            practice[f"{f}_n"] = practice.get(f"{f}_n", 0) + 1
            practice[f"{f}_won"] = practice.get(f"{f}_won", 0) + int(won)
            practice[f"{f}_heart"] = practice.get(f"{f}_heart", 0) + int(heart > 0)
        self.fresh, self.fresh_drills = [], []
        return {
            "neow": neow,
            "practice": practice,
            **{k: self.last[k] for k in ("entropy", "kl", "explained")},
        }

    def examine(self):
        g = Greedy(
            self.ema,
            self.tables,
            self.a.character,
            self.device,
            min(self.a.envs, 256),
            self.a.threads,
        )
        row = {
            "eval": True,
            "decisions": self.decisions,
            **summary(g.play(self.a.eval_seed, range(self.a.eval_runs))),
        }
        self.log(row)
        print("EVAL", {k: v for k, v in row.items() if k != "eval"}, flush=True)

    def run(self, stop=None):
        a = self.a
        self.updates_here, self.stopping = 0, False

        def end(number, _):  # finish this update, save, end; a second signal ends at once
            self.stopping = True
            signal.signal(number, signal.SIG_DFL)

        signal.signal(signal.SIGTERM, end)
        signal.signal(signal.SIGINT, end)
        saved = time.time()
        examined = self.decisions // a.eval_every if a.eval_every else 0
        begin = time.time()
        goal = min(a.decisions, a.until or a.decisions)
        while self.decisions < goal and (stop is None or self.updates_here < stop):
            t0 = time.time()
            batch = self.collect()
            t1 = time.time()
            info = self.update(*batch)
            t2 = time.time()
            self.decisions += info["rows"]
            self.updates += 1
            self.updates_here += 1
            self.last = info
            row = {
                "update": self.updates, "decisions": self.decisions,
                "per_second": round(info["rows"] / (t2 - t0)), "collect": round(t1 - t0, 2),
                "learn": round(t2 - t1, 2),
                **{k: round(v, 5) if isinstance(v, float) else v for k, v in info.items()},
                "errors": self.errors, "starts": self.store.counts(),
                "practice": {f: [len(q), round(sum(q) / len(q), 3)] for f, q in sorted(self.drills.items())},
            }  # fmt: skip
            if self.runs:
                row["neow"] = summary(list(self.runs))
            self.log(row)
            if self.updates % a.print_every == 0:
                neow = row.get("neow", {})
                print(
                    f"{self.updates} {self.decisions:,} {row['per_second']}/s kl {info['kl']:.4f} "
                    f"ent {info['entropy']:.3f} ev {info['explained']:.2f} "
                    f"floor {neow.get('mean_floor')} act2 {neow.get('act2')} act3 {neow.get('act3')} "
                    f"heart {neow.get('hearts')} of {neow.get('runs')}",
                    flush=True,
                )
            if a.eval_every and self.decisions // a.eval_every > examined:
                examined = self.decisions // a.eval_every
                self.examine()
            if self.team:
                self.team.after(info["rows"], t2 - t0)
            if time.time() - saved > a.save_minutes * 60:
                self.checkpoint()
                saved = time.time()
            if a.max_memory and memory() > a.max_memory:
                print(f"Using {memory():.1f} GB: saved, start me again with --resume", flush=True)
                break
            if self.stopping or (a.hours and time.time() - begin > a.hours * 3600):
                break
        self.checkpoint()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="runs/a20train")
    p.add_argument(
        "--resume", action="store_true", help="go on from last.pt in --output, if there is one"
    )
    p.add_argument("--character", choices=CHARACTERS, default="defect")
    p.add_argument("--arch", choices=ARCHS, default="t128")
    p.add_argument(
        "--init",
        default="",
        help="a public Apotheosis network, e.g. silent_sbc3 (t256 only), or a checkpoint of ours (.pt)",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="with --init or --anchor: updates that only fit values",
    )
    p.add_argument("--starts", type=Path, help="practice starts written by a20train.snapshots")
    p.add_argument("--practice", type=float, default=0.25, help="share of the games started late")
    p.add_argument(
        "--own-share",
        type=float,
        default=0.5,
        help="share of the practice from bosses this training reached itself, not from --starts",
    )
    p.add_argument(
        "--decks", type=Path, help="engine scenarios to practise too, e.g. with winners' decks"
    )
    p.add_argument(
        "--deck-share", type=float, default=0.5, help="with --decks: their share of the practice"
    )
    p.add_argument("--decisions", type=int, default=200_000_000)
    p.add_argument(
        "--until",
        type=int,
        default=0,
        help="end, saved, at this many; --resume goes on (0: at --decisions)",
    )
    p.add_argument(
        "--hours", type=float, default=0, help="stop, saved, after this long (0: no limit)"
    )
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument(
        "--micro", type=int, default=1024, help="rows per pass: lower it when memory runs out"
    )
    p.add_argument(
        "--buckets", type=int, default=0, help="split passes by length: less padding (0: as built)"
    )
    p.add_argument(
        "--fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="learn rows of similar length together, and on CUDA add the attention's biases in one step: "
        "the same gradient up to rounding, in fewer and fuller calls to the GPU",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument(
        "--sharpen",
        type=float,
        default=1.0,
        help="play and learn with the scores times this; for a start that a20train.clone taught",
    )
    p.add_argument("--scale-acts", action="store_true", help="scale the advantages within each act")
    p.add_argument("--anchor", default="", help="weights the policy is held close to")
    p.add_argument("--anchor-weight", type=float, default=0.3, help="how strongly it is held")
    p.add_argument(
        "--value-lr", type=float, default=0, help="another learning rate for the value layers"
    )
    p.add_argument("--gamma", type=float, default=0.9995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--floor-weight", type=float, default=0.02)
    p.add_argument("--boss-weight", type=float, default=1.0)
    p.add_argument("--key-weight", type=float, default=0.05)
    p.add_argument("--heart-weight", type=float, default=3.0)
    p.add_argument("--hp-weight", type=float, default=0.3)
    p.add_argument(
        "--eval-every", type=int, default=10_000_000, help="decisions between greedy checks"
    )
    p.add_argument("--eval-runs", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=88000, help="for the checks along the way only")
    p.add_argument(
        "--team", default="", help="shared folder: train with other machines (a20train.team)"
    )
    p.add_argument("--member", type=int, default=0, help="this machine's number in the team")
    p.add_argument("--slot", type=int, default=600, help="seconds between the team's averages")
    p.add_argument(
        "--margin", type=float, default=10, help="seconds kept free at the end of a slot"
    )
    p.add_argument("--patience", type=float, default=120, help="seconds to wait for the leader")
    p.add_argument(
        "--warm-rounds",
        type=int,
        default=1,
        help="with --init or --anchor in a team: rounds that only fit values",
    )
    p.add_argument(
        "--max-memory", type=float, default=0, help="save and end above this many GB (0: never)"
    )
    p.add_argument("--save-minutes", type=float, default=10)
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--threads", type=int, default=0, help="engine threads (0: all)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seed", type=int, default=1)
    return p


def main():
    a = parser().parse_args()
    card = claim_gpu(a.device)  # noqa: F841 - held until the program ends
    Trainer(a).run()


if __name__ == "__main__":
    main()
