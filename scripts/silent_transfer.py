"""Train our own action scorer for the Silent on the published network's frozen features.

The feature extractor stays the one of `silent_sbc3`; its policy matrices are only used as the
teacher. Runs with engine 2.0.0 like scripts/silent_upstream.py. No search and no assists.
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, eval_seed, train_seed

from . import silent_upstream as upstream

REVISION = "ee9b705d245a5c037a0f22a81c981343b9220806"
MASTER = 8611  # training seeds only
EVALUATION = 973101
FOLDER = Path("experiments/silent-transfer")
FIELDS = ("kind", "group", "sizes", "context", "moves", "scores", "run")


class Head(torch.nn.Module):
    """A scorer per decision kind plus low-rank contextual corrections per decision group."""

    def __init__(self, rank=48, groups=3, kinds=16, width=256):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.base = torch.nn.Parameter(torch.zeros(kinds, width))
        self.left = torch.nn.Parameter(torch.randn(groups, width, rank) / math.sqrt(width))
        self.right = torch.nn.Parameter(torch.zeros(groups, rank, width))

    def forward(self, kind, group, context):
        group = group if len(self.left) > 1 else torch.zeros_like(group)
        hidden = torch.einsum("nd,ndr->nr", context - self.center, self.left[group])
        return self.base[kind] + torch.einsum("nr,nrd->nd", hidden, self.right[group])

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez_compressed(
                f,
                character="silent",
                revision=REVISION,
                backbone=upstream.HASHES["models/silent_sbc3/agent.npz"],
                **{k: v.cpu().numpy() for k, v in self.state_dict().items()},
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["character"]) != "silent"
                or str(z["revision"]) != REVISION
                or str(z["backbone"]) != upstream.HASHES["models/silent_sbc3/agent.npz"]
            ):
                raise ValueError("The head belongs to another feature extractor")
            state = {k: torch.from_numpy(z[k]) for k in ("center", "base", "left", "right")}
        groups, width, rank = state["left"].shape
        head = cls(rank, groups, len(state["base"]), width)
        head.load_state_dict(state)
        return head.eval()


class Actor:
    """Score with the student, or the teacher without one, and optionally keep the examples."""

    def __init__(self, trunk, head=None, store=None):
        self.trunk, self.store = trunk, store
        self.head = head.to(trunk.device) if head else None

    @torch.inference_mode()
    def __call__(self, batch):
        x, context = self.trunk.features(batch)
        scores = teacher = self.trunk.policy_scores(batch, x, context)
        if self.head:
            kind, group = (
                torch.tensor([b[k] for b in batch], device=x.device) for k in ("kind", "group")
            )
            scores = torch.einsum("nld,nd->nl", x, self.head(kind, group, context))
        if self.store is not None:
            self.keep(batch, x, context, teacher)
        return scores.cpu().numpy()

    def keep(self, batch, x, context, teacher):
        rows, columns, kept = [], [], []
        for i, b in enumerate(batch):
            picks = np.flatnonzero(b["action"] >= 0)
            if len(picks) > 1:
                kept.append(i)
                rows.append(np.full(len(picks), i))
                columns.append(picks)
        if not kept:
            return
        index = tuple(
            torch.from_numpy(np.concatenate(v)).to(x.device).long() for v in (rows, columns)
        )
        self.store["moves"].append(x[index].half().cpu().numpy())
        self.store["scores"].append(teacher[index].cpu().numpy())
        self.store["context"].append(context[kept].half().cpu().numpy())
        self.store["sizes"].append(np.array([len(r) for r in rows]))
        for k in ("kind", "group", "run"):
            self.store[k].append(np.array([batch[i][k] for i in kept]))


def training_seed(master, index):
    seed = int(train_seed(master, 0, index))
    if seed & EVAL_BIT:
        raise ValueError("Evaluation seeds are reserved")
    return seed


def collect(args):
    """Let the student (or the teacher) play training starts and label them with the teacher."""
    if args.data.exists():
        raise FileExistsError(args.data)
    head = Head.load(args.model) if args.model else None
    store = {k: [] for k in FIELDS}
    args.master = MASTER
    todo = list(range(args.start, args.start + args.episodes))
    begin, results = time.time(), []
    games = upstream.play_gpu(args, todo, lambda trunk: Actor(trunk, head, store), training_seed)
    for row in games:
        results.append({k: row[k] for k in ("index", "seed", "floor", "heart_killed")})
        if len(results) % 16 == 0:
            wins = sum(r["heart_killed"] for r in results)
            print(f"{len(results)}/{len(todo)}: {wins} Heart kills", flush=True)
    if sorted(r["index"] for r in results) != todo:
        raise RuntimeError("Some starts did not finish")
    args.data.parent.mkdir(parents=True, exist_ok=True)
    data = {k: np.concatenate(v) for k, v in store.items()}
    with args.data.open("wb") as f:
        np.savez(f, **data)
    summary = {
        "actor": str(args.model) if args.model else "teacher",
        "start": args.start,
        "episodes": len(results),
        "heart_killed": sum(r["heart_killed"] for r in results),
        "choices": len(data["sizes"]),
        "seconds": round(time.time() - begin),
    }
    args.data.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


class Examples:
    """Choices with a varying number of moves, held in main memory."""

    def __init__(self, parts):
        for k in FIELDS:
            setattr(self, k, torch.from_numpy(np.concatenate([p[k] for p in parts])))
        self.sizes = self.sizes.long()
        self.starts = self.sizes.cumsum(0) - self.sizes

    def __len__(self):
        return len(self.sizes)

    def batch(self, idx, device):
        """Pad the moves of the selected choices."""
        sizes = self.sizes[idx]
        order = torch.arange(int(sizes.max()))
        real = order < sizes[:, None]
        rows = (self.starts[idx][:, None] + order)[real]
        moves = torch.zeros(*real.shape, self.moves.shape[1], dtype=torch.float16)
        moves[real] = self.moves[rows]
        scores = torch.full(real.shape, -torch.inf)
        scores[real] = self.scores[rows]
        inputs = (self.kind[idx], self.group[idx], self.context[idx], moves, scores, real)
        kind, group, context, moves, scores, real = (
            x.pin_memory().to(device, non_blocking=True) for x in inputs
        )
        return kind.long(), group.long(), context.float(), moves.float(), scores, real


def load(paths, holdout):
    """Hold out the last runs of every collection, so no run is on both sides."""
    training, validation = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in FIELDS}
        edge = np.sort(np.unique(data["run"]))[-holdout]
        keep = data["run"] < edge
        moves = np.repeat(keep, data["sizes"])
        for part, choice, move in ((training, keep, moves), (validation, ~keep, ~moves)):
            part.append(
                {k: v[move if k in ("moves", "scores") else choice] for k, v in data.items()}
            )
    return Examples(training), [Examples([v]) for v in validation]


def predict(head, batch):
    kind, group, context, moves, scores, real = batch
    out = torch.einsum("nld,nd->nl", moves, head(kind, group, context))
    return out.masked_fill(~real, -torch.inf), scores, real


def loss_of(out, scores, real, squared):
    """Cross entropy to the teacher's distribution plus its centered score differences."""
    log_p = out.log_softmax(1).masked_fill(~real, 0)
    q = scores.softmax(1)
    log_q = scores.log_softmax(1).masked_fill(~real, 0)
    divergence = (q * (log_q - log_p)).sum(1).mean()
    error = (out - scores).masked_fill(~real, 0)
    error = (error - error.sum(1, keepdim=True) / real.sum(1, keepdim=True)).masked_fill(~real, 0)
    return divergence + squared * error.square().sum() / real.sum()


@torch.inference_mode()
def validate(head, data, device):
    same = lost = 0.0
    for idx in torch.arange(len(data)).split(8192):
        out, scores, _ = predict(head, data.batch(idx, device))
        gap = scores.max(1).values - scores.gather(1, out.argmax(1, keepdim=True))[:, 0]
        same += float((gap < 1e-3).sum())
        lost += float(gap.sum())
    return {"agreement": round(same / len(data), 5), "score_lost": round(lost / len(data), 5)}


def fit(args):
    torch.manual_seed(args.seed)
    device = "cuda"
    training, validation = load(args.data, args.holdout)
    if args.model:
        head = Head.load(args.model)
    else:
        head = Head(args.rank, args.groups)
        head.center.copy_(training.context.float().mean(0))
    head.to(device).train()
    steps = args.epochs * math.ceil(len(training) / args.batch)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, steps, pct_start=0.05)
    log = {"parameters": sum(p.numel() for p in head.parameters()), "choices": len(training)}
    print(json.dumps(log), flush=True)
    for epoch in range(1, args.epochs + 1):
        for idx in torch.randperm(len(training)).split(args.batch):
            loss = loss_of(*predict(head, training.batch(idx, device)), args.squared)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        scores = [validate(head, v, device) for v in validation]
        print(json.dumps({"epoch": epoch, "loss": round(loss.item(), 5), "validation": scores}))
    log.update(
        data=[p.stem for p in args.data],
        rank=args.rank,
        groups=args.groups,
        epochs=args.epochs,
        squared=args.squared,
        validation=scores,
    )
    head.save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n")


def play(args):
    """Play evaluation starts with the student. Resumable, like the upstream evaluation."""
    head = Head.load(args.model)
    rows = upstream.read(args.output)
    wanted = range(args.start, args.start + args.episodes)
    done = {r["index"] for r in rows}
    if len(done) != len(rows) or not done <= set(wanted):
        raise ValueError("Duplicate or unexpected indices")
    if any(r["seed"] != int(eval_seed(args.master, r["index"])) for r in rows):
        raise ValueError("The file holds another seed group")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wins = sum(r["heart_killed"] for r in rows)
    todo = [i for i in wanted if i not in done]
    with args.output.open("a", encoding="utf8", newline="\n") as f:
        for row in upstream.play_gpu(args, todo, lambda trunk: Actor(trunk, head)):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            done.add(row["index"])
            wins += row["heart_killed"]
            print(f"{len(done)}/{args.episodes}: {wins} Heart kills", flush=True)


def reference(row, head):
    """Score one encoded state on the CPU with the published numpy blocks."""
    net, x = upstream.net, row["x"]
    relations = row["rel"].astype(np.float32)
    for block in net.blocks:
        x = net._block(block, x, tuple(relations))
    x = upstream.sys.modules["upstream_net"].layer_norm(x, *net.ln, net.eps)
    kind, group = row["kind"], row["group"] if len(head["left"]) > 1 else 0
    context = x[row["anchor"]] - head["center"]
    return x @ (head["base"][kind] + context @ head["left"][group] @ head["right"][group])


def _check(task):
    root, model, row, every = task
    if not hasattr(upstream, "net"):
        upstream.load(root)
    with np.load(model) as z:
        head = {k: z[k] for k in ("center", "base", "left", "right")}
    game = upstream.Game(root, row["seed"])
    count = wrong = 0
    ends = []
    for i, action in enumerate(row["actions"]):
        if i % every == row["index"] % every:
            state = upstream.prepare(game.observe())
            wrong += upstream.choose(state, reference(state, head)) != action
            count += 1
        ends.append(game.step(action))
    if any(ends[:-1]) or not ends[-1] or any(row[k] != v for k, v in game.result().items()):
        raise ValueError(f"Replay mismatch at index {row['index']}")
    return count, wrong, row["heart_killed"]


def verify(args):
    """Replay every run and recompute a sample of its choices on the CPU."""
    rows = upstream.read(args.output)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [(args.root, args.model, r, args.every) for r in rows]
        counts = np.array(list(pool.map(_check, tasks, chunksize=4)))
    checked, wrong, wins = counts.sum(0)
    print(f"replayed {len(rows)} runs, {wins} Heart kills; {wrong}/{checked} choices differ")


def compare(teacher, student):
    """Paired difference in Heart kills on the same starts, with a 95% interval."""
    old, new = ({r["index"]: r for r in rows} for rows in (teacher, student))
    if old.keys() != new.keys() or any(old[i]["seed"] != new[i]["seed"] for i in old):
        raise ValueError("The two policies played different starts")
    change = np.array([new[i]["heart_killed"] - old[i]["heart_killed"] for i in sorted(old)])
    middle, half = change.mean(), 1.959963984540054 * change.std(ddof=1) / math.sqrt(len(change))
    return {
        "gained": int((change > 0).sum()),
        "lost": int((change < 0).sum()),
        "difference": round(float(middle), 6),
        "interval95": [round(float(middle - half), 6), round(float(middle + half), 6)],
    }


def report(args):
    """Save all starts and the paired comparison with the published network."""
    rows = upstream.read(args.output)
    if {r["index"] for r in rows} != set(range(1024)):
        raise ValueError("The evaluation is incomplete")
    teacher = upstream.read(Path("experiments/silent-upstream/runs.jsonl.gz"))
    digest = upstream.hashlib.sha256(args.model.read_bytes()).hexdigest()
    upstream.report(rows, FOLDER, EVALUATION, head=digest, versus_teacher=compare(teacher, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/silent-upstream/teacher"))
    parser.add_argument("--workers", type=int, default=10)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "play"):
        p = commands.add_parser(name)
        p.add_argument("--model", type=Path, required=name == "play")
        p.add_argument("--start", type=int, default=0)
        p.add_argument("--episodes", type=int, default=1024 if name == "play" else 256)
        p.add_argument("--slots", type=int, default=12)
        p.set_defaults(content=None)
    commands.choices["collect"].add_argument("data", type=Path)
    commands.choices["play"].add_argument("output", type=Path)
    commands.choices["play"].add_argument("--master", type=int, default=EVALUATION)
    p = commands.add_parser("fit")
    p.add_argument("output", type=Path)
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--model", type=Path, help="Continue from this head")
    p.add_argument("--rank", type=int, default=48)
    p.add_argument("--groups", type=int, default=3, choices=(1, 3))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--squared", type=float, default=0.1)
    p.add_argument("--holdout", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p = commands.add_parser("verify")
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--every", type=int, default=40)
    p = commands.add_parser("report")
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "fit":
        upstream.check(args.root)
    actions = {"collect": collect, "fit": fit, "play": play, "verify": verify, "report": report}
    actions[args.command](args)


if __name__ == "__main__":
    main()
