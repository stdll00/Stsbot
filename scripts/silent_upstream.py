"""Play the published Apotheosis Silent on unused A20H starts, then replay every run.

Runs in its own environment because the network needs engine 2.0.0 (see
experiments/silent-upstream/README.md). No search, no assists, no hidden information.
"""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import multiprocessing.connection
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sts_env import VecEnv, eval_seed

HASHES = {
    "models/silent_sbc3/agent.json": (
        "ac574829bdc46829b1ee85ba9943eb89bf110d6b77ccc26c08b3cfdb4433f527"
    ),
    "models/silent_sbc3/agent.npz": (
        "f1fc254fc5dea5a76925233bb1c2cfaed9dd326388321e3b142f6fc6f6ebca5e"
    ),
    "python/sts_bridge/net.py": "40e8fe6463216deca0f2ba72c46ab44dbc96040c8c27be17ce1309a729c087e1",
}
STATS = ("ascension", "start_floor", "act", "floor", "hp", "decisions", "heart_killed")


def check(root):
    for name, digest in HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    if version("self-sts-engine") != "2.0.0":
        raise RuntimeError("Expected self-sts-engine 2.0.0")


def config(root, content):
    settings = json.loads((root / "models/silent_sbc3/agent.json").read_text())["env_config"]
    sts = dict(settings["sts"], neow_ascension=20)
    if content:
        sts["content"] = content
    return {**settings, "illegal": "raise", "sts": sts}


class Game:
    def __init__(self, root, seed, content=None):
        self.env = VecEnv(1, num_threads=1, seed=1, config=config(root, content))
        self.schema = self.env.schema()
        self.ring = self.env.alloc_ring(T=2)
        self.slot = 0
        self.env.set_seed_queue(0, [seed])
        self.env.reset()
        if int(self.env.episode_seeds()[0]) != seed:
            raise ValueError("The engine did not start the requested seed")

    def observe(self):
        return {k: self.ring[k][self.slot] for k in self.schema.obs_tables}

    def step(self, action):
        self.slot ^= 1
        self.env.step(np.array([action]), out_slot=self.slot)
        if self.ring["error_code"][self.slot].any() or self.ring["truncated"][self.slot].any():
            raise RuntimeError("Invalid or truncated run")
        return bool(self.ring["terminated"][self.slot][0])

    def result(self):
        stats = self.ring["ep_stats"][self.slot, 0]
        row = {k: int(stats[self.schema.col("ep_stats", k)]) for k in STATS}
        row["outcome"] = self.schema.enums["outcome"][
            int(stats[self.schema.col("ep_stats", "outcome")])
        ]
        if (
            row["ascension"] != 20
            or row["start_floor"]
            or row["outcome"]
            in (
                "ENGINE_ERROR",
                "UNIMPLEMENTED",
                "NONE",
            )
        ):
            raise RuntimeError(f"Invalid run: {row}")
        return row


def load(root):
    global net, greedy
    spec = importlib.util.spec_from_file_location("upstream_net", root / "python/sts_bridge/net.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    net = module.Net.load(root / "models/silent_sbc3")
    greedy = module.greedy_action


def play(task):
    root, master, index, content = task
    seed = int(eval_seed(master, index))
    game = Game(root, seed, content)
    start = time.time()
    actions = []
    while True:
        obs = game.observe()
        actions.append(int(net.greedy(obs, obs["mask"])))
        if game.step(actions[-1]):
            row = {"index": index, "seed": seed, **game.result()}
            return {**row, "seconds": round(time.time() - start, 1), "actions": actions}


class Trunk:
    """The transformer blocks of the numpy network, batched on the GPU in float32."""

    def __init__(self, net, device="cuda"):
        import torch

        self.torch, self.device, self.net = torch, device, net
        torch.set_num_threads(1)

        def put(x):
            return torch.from_numpy(np.ascontiguousarray(x)).to(device)

        self.blocks = []
        for block in net.blocks:
            row = {k: (put(block[k].wt), put(block[k].b)) for k in ("qkv", "proj", "fc1", "fc2")}
            row.update({k: tuple(map(put, block[k])) for k in ("ln1", "ln2")})
            row["bias"] = put(np.stack([block[k] for k in ("same", "src", "sib", "intent")], 1))
            self.blocks.append(row)
        self.ln = tuple(map(put, net.ln))
        if any(w.b is not None for w in net.w_pi):
            raise ValueError("Expected policy matrices without a bias")
        self.policy = put(np.stack([w.wt for w in net.w_pi]))

    def features(self, batch):
        """Return the normalized token outputs and those of each state's GLOBAL token."""
        torch, eps = self.torch, self.net.eps
        f = torch.nn.functional
        with torch.inference_mode():
            n, length = len(batch), max(len(x["x"]) for x in batch)
            length = -(-length // 16) * 16
            tokens = np.zeros((n, length, self.net.d), dtype=np.float32)
            relations = np.zeros((n, 4, length, length), dtype=np.uint8)
            keep = np.zeros((n, length), dtype=bool)
            for i, x in enumerate(batch):
                k = len(x["x"])
                tokens[i, :k], relations[i, :, :k, :k], keep[i, :k] = x["x"], x["rel"], True
            x = torch.from_numpy(tokens).to(self.device)
            relations = torch.from_numpy(relations).to(self.device).float()
            hidden = ~torch.from_numpy(keep).to(self.device)[:, None, None]
            for b in self.blocks:
                y = f.layer_norm(x, x.shape[-1:], *b["ln1"], eps)
                y = (y @ b["qkv"][0] + b["qkv"][1]).reshape(n, length, 3, self.net.heads, -1)
                q, k, v = y.permute(2, 0, 3, 1, 4)
                bias = torch.einsum("hr,nrij->nhij", b["bias"], relations)
                bias = bias.masked_fill(hidden, -torch.inf)
                a = f.scaled_dot_product_attention(q, k, v, attn_mask=bias)
                x = x + a.transpose(1, 2).reshape(n, length, -1) @ b["proj"][0] + b["proj"][1]
                y = f.layer_norm(x, x.shape[-1:], *b["ln2"], eps)
                y = f.gelu(y @ b["fc1"][0] + b["fc1"][1])
                x = x + y @ b["fc2"][0] + b["fc2"][1]
            x = f.layer_norm(x, x.shape[-1:], *self.ln, eps)
            anchor = torch.tensor([b["anchor"] for b in batch], device=self.device)
            return x, x[torch.arange(n, device=self.device), anchor]

    def policy_scores(self, batch, x, anchor):
        torch = self.torch
        with torch.inference_mode():
            matrix = self.policy[torch.tensor([b["group"] for b in batch], device=self.device)]
            return torch.einsum("nld,nd->nl", x @ matrix, anchor) / math.sqrt(self.net.d)

    def __call__(self, batch):
        return self.policy_scores(batch, *self.features(batch)).cpu().numpy()


def prepare(obs):
    """Encode one observation on the CPU with the published numpy code."""
    tokens, fractions = net.encode(obs, obs["mask"])
    matrix = net._policy_matrix(obs)
    return {
        "x": net._embed(tokens, fractions),
        "rel": np.stack(net._relations(tokens)).astype(np.uint8),
        "action": tokens.action,
        "anchor": tokens.types.index("GLOBAL"),
        "group": next(i for i, w in enumerate(net.w_pi) if w is matrix),
        "kind": int(net._table(obs, "scalars")[net.col["scalars"]["decision_kind"]]),
    }


def choose(row, scores):
    logits = np.full(net.actions, -1e9, dtype=np.float32)
    picks = np.flatnonzero(row["action"] >= 0)
    logits[row["action"][picks]] = scores[picks]
    return greedy(logits)


def host(pipe, root, content):
    """Hold several games in one CPU process and exchange encoded states for scores."""
    load(root)
    games = {}
    while (message := pipe.recv()) is not None:
        fresh, scores = message
        ended = []
        for slot, score in scores.items():
            game = games[slot]
            game["actions"].append(choose(game["row"], score))
            if game["env"].step(game["actions"][-1]):
                seconds = round(time.time() - game["start"], 1)
                result = {**game["id"], **game["env"].result(), "seconds": seconds}
                ended.append((slot, {**result, "actions": game["actions"]}))
                del games[slot]
        for slot, index, seed in fresh:
            games[slot] = {
                "id": {"index": index, "seed": seed},
                "env": Game(root, seed, content),
                "actions": [],
                "start": time.time(),
            }
        for game in games.values():
            game["row"] = {**prepare(game["env"].observe()), "run": game["id"]["index"]}
        pipe.send(({slot: game["row"] for slot, game in games.items()}, ended))


def play_gpu(args, todo, build=None, seed=eval_seed):
    """Yield finished runs. Every requested index is played to its end.

    `build` turns the trunk into another scorer of encoded states, e.g. one with its own head.
    """
    import torch

    torch.cuda.set_per_process_memory_fraction(0.3)
    load(args.root)
    scorer = Trunk(net)
    if build:
        scorer = build(scorer)
    context = mp.get_context("spawn")
    hosts = []
    for _ in range(args.workers):
        pipe, child = context.Pipe()
        worker = context.Process(target=host, args=(child, args.root, args.content), daemon=True)
        worker.start()
        child.close()
        hosts.append((pipe, worker))
    todo = [(i, int(seed(args.master, i))) for i in reversed(todo)]
    for w, (pipe, _) in enumerate(hosts):
        fresh = [(s, *todo.pop()) for s in range(args.slots) if todo]
        pipe.send((fresh, {}))
        hosts[w] = (*hosts[w], len(fresh))
    active = {w: h[2] for w, h in enumerate(hosts) if h[2]}
    while active:
        # Serve whichever hosts are ready instead of waiting for the slowest one.
        ready = mp.connection.wait([hosts[w][0] for w in active])
        replies = [(w, hosts[w][0].recv()) for w in list(active) if hosts[w][0] in ready]
        flat = [(w, slot, row) for w, (rows, _) in replies for slot, row in rows.items()]
        flat.sort(key=lambda x: len(x[2]["x"]))
        scores = {w: {} for w, _ in replies}
        for start in range(0, len(flat), 64):
            group = flat[start : start + 64]
            for (w, slot, row), score in zip(group, scorer([x[2] for x in group]), strict=True):
                scores[w][slot] = score[: len(row["x"])]
        for w, (_, ended) in replies:
            fresh = [(slot, *todo.pop()) for slot, _ in ended if todo]
            active[w] += len(fresh) - len(ended)
            if active[w]:
                hosts[w][0].send((fresh, scores[w]))
            else:
                del active[w]
            yield from (row for _, row in ended)
    for pipe, worker, _ in hosts:
        pipe.send(None)
        worker.join()


def verify(task):
    root, row, content = task
    game = Game(root, row["seed"], content)
    ends = [game.step(a) for a in row["actions"]]
    if any(ends[:-1]) or not ends[-1] or any(row[k] != v for k, v in game.result().items()):
        raise ValueError(f"Replay mismatch at index {row['index']}")
    return row["heart_killed"]


def play_cpu(args, todo):
    with ProcessPoolExecutor(args.workers, initializer=load, initargs=(args.root,)) as pool:
        jobs = [pool.submit(play, (args.root, args.master, i, args.content)) for i in todo]
        for job in as_completed(jobs):
            yield job.result()


def read(path):
    if not path.exists():
        return []
    if path.suffix == ".gz":
        return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def wilson(wins, total, z=1.959963984540054):
    rate, scale = wins / total, 1 + z * z / total
    middle = (rate + z * z / (2 * total)) / scale
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    return middle - half, middle + half


def summarize(rows):
    """Count every start, including runs that end at a cap."""
    wins = sum(r["heart_killed"] for r in rows)
    low, high = wilson(wins, len(rows))
    outcomes = sorted({r["outcome"] for r in rows})
    return {
        "starts": len(rows),
        "heart_killed": wins,
        "rate": round(wins / len(rows), 6),
        "wilson95": [round(low, 6), round(high, 6)],
        "reached": {
            str(k): sum(r["floor"] >= k for r in rows) for k in (17, 33, 34, 50, 51, 55, 56)
        },
        "outcomes": {k: sum(r["outcome"] == k for r in rows) for k in outcomes},
        "decisions": sum(r["decisions"] for r in rows),
    }


def report(rows, folder, master, **extra):
    """Write a table of all starts, their actions and the counts."""
    rows = sorted(rows, key=lambda r: r["index"])
    folder.mkdir(parents=True, exist_ok=True)
    fields = ("index", "seed", "act", "floor", "hp", "decisions", "outcome", "heart_killed")
    with (folder / "runs.csv").open("w", encoding="utf8", newline="") as f:
        table = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    text = "".join(
        json.dumps({k: v for k, v in r.items() if k != "seconds"}, separators=(",", ":")) + "\n"
        for r in rows
    )
    (folder / "runs.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
    summary = {"master": master, "model": HASHES, **extra, **summarize(rows)}
    text = json.dumps(summary, indent=2) + "\n"
    (folder / "summary.json").write_text(text, encoding="utf8", newline="\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("play", "verify", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs/silent-upstream/teacher"))
    parser.add_argument("--master", type=int, default=973101)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--slots", type=int, default=8, help="Games per process with --gpu")
    parser.add_argument("--gpu", action="store_true", help="Batch the transformer with PyTorch")
    parser.add_argument("--content", help="Override the engine content mode, e.g. exact")
    args = parser.parse_args()
    if args.command != "report":
        check(args.root)
    rows = read(args.output)
    wanted = range(args.start, args.start + args.episodes)
    done = {r["index"] for r in rows}
    if len(done) != len(rows) or not done <= set(wanted):
        raise ValueError("Duplicate or unexpected indices")
    if any(r["seed"] != int(eval_seed(args.master, r["index"])) for r in rows):
        raise ValueError("The file holds another seed group")
    if args.command != "play" and done != set(wanted):
        raise ValueError(f"{len(done)}/{args.episodes} runs finished")
    if args.command == "report":
        report(rows, Path("experiments/silent-upstream"), args.master)
        return
    if args.command == "verify":
        with ProcessPoolExecutor(args.workers) as pool:
            tasks = [(args.root, r, args.content) for r in rows]
            wins = sum(pool.map(verify, tasks, chunksize=8))
        print(f"replayed {len(rows)} runs, {wins} Heart kills")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wins = sum(r["heart_killed"] for r in rows)
    todo = [i for i in wanted if i not in done]
    source = play_gpu if args.gpu else play_cpu
    with args.output.open("a", encoding="utf8", newline="\n") as f:
        for row in source(args, todo):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            done.add(row["index"])
            wins += row["heart_killed"]
            print(f"{len(done)}/{args.episodes}: {wins} Heart kills", flush=True)


if __name__ == "__main__":
    main()
