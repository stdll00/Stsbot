"""Distil pi3c10's contextual scoring vectors on Ironclad training runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, train_seed

from ..cli import positive, seed_value
from . import heart, teacher
from .characters import DEFAULT, PROFILES
from .environment import CONFIG, Runs
from .survival import Survival
from .transfer import TIE, GroupedHead, PolicyHead


def _init(root, source):
    torch.set_num_threads(1)
    heart._init(root, source, DEFAULT)


def _collect(task):
    seed, path = task
    if seed & EVAL_BIT:
        raise ValueError("Evaluation seeds are reserved")
    game = Runs(1, 0, [seed])
    schema = game.schema
    screen, turn = (schema.col("scalars", key) for key in ("decision_kind", "turn"))
    rows = []

    def choose(obs, kind):
        legal = np.flatnonzero(obs["mask"])
        if len(legal) == 1:
            return int(legal[0])
        ids, context, moves = heart.encoder(obs)
        rows.append((context, moves, kind, obs["scalars"][turn] > 0))
        return heart.model.pick(kind, context, moves, ids)

    select = Survival(game, choose)
    for _ in range(CONFIG["decision_cap"]):
        obs = {k: v[0] for k, v in game.observe().items()}
        action = select(obs, int(obs["scalars"][screen]))
        if game.step([action])["terminated"][0]:
            game.result(0)
            contexts, moves, kinds, combat = zip(*rows, strict=True)
            np.savez(
                path,
                seed=seed,
                character=DEFAULT,
                revision=teacher.REVISION,
                context=np.stack(contexts),
                moves=np.concatenate(moves),
                sizes=[len(m) for m in moves],
                kinds=kinds,
                combat=combat,
            )
            return len(rows)
    raise RuntimeError("Incomplete Ironclad run")


def fit(context, targets, rank):
    """Reduced-rank regression of contextual vectors, regularized before whitening."""
    x = context.double()
    if not 0 < rank <= x.shape[1]:
        raise ValueError("Invalid projection rank")
    gram = x.T @ x
    gram.diagonal().add_(1e-5)
    chol = torch.linalg.cholesky(gram)
    rhs = x.T @ targets.double()
    whitened = torch.linalg.solve_triangular(chol, rhs, upper=False)
    u, s, vt = torch.linalg.svd(whitened, full_matrices=False)
    left = torch.linalg.solve_triangular(chol.T, u[:, :, :rank], upper=True)
    right = s[:, :rank, None] * vt[:, :rank]
    return left.float(), right.float()


def _choices(w, moves, owner, starts):
    scores = (w.numpy()[owner] * moves).sum(1)
    best = np.maximum.reduceat(scores, starts)
    ids = np.where(scores >= best[owner] - TIE, np.arange(len(owner)), len(owner))
    return np.minimum.reduceat(ids, starts)


@torch.no_grad()
def agreement(games, baseline, model, weights):
    hits = np.zeros(2, dtype=int)
    count = 0
    for data in games:
        x = torch.from_numpy(data["context"])
        kinds = torch.from_numpy(data["kinds"]).long()
        groups = model.groups[kinds].masked_fill(torch.from_numpy(data["combat"]), 0)
        sizes, moves = data["sizes"], data["moves"]
        owner = np.repeat(np.arange(len(x)), sizes)
        starts = sizes.cumsum() - sizes

        rows = torch.arange(len(x))
        expert = _choices((x @ weights)[groups, rows], moves, owner, starts)
        old = _choices(baseline(kinds, x), moves, owner, starts)
        new = _choices(((x @ model.left) @ model.right)[groups, rows], moves, owner, starts)
        hits += [(old == expert).sum(), (new == expert).sum()]
        count += len(x)
    return {
        "validation_choices": count,
        "transfer_hits": int(hits[0]),
        "grouped_hits": int(hits[1]),
    }


def train(root, folder, episodes, holdout, seed, rank, workers, device, reuse):
    if not 0 < holdout < episodes:
        raise ValueError("Need separate training and validation runs")
    teacher.prepare(root)
    folder.mkdir(exist_ok=True, parents=True)
    source = Path("models/a20/transfer.npz")
    tasks = [(int(train_seed(seed, 0, i)), folder / f"{i}.npz") for i in range(episodes)]
    if not reuse:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(root, source)) as pool:
            for i, n in enumerate(pool.map(_collect, tasks), 1):
                print(f"{i}/{episodes} games, {n} decisions", flush=True)

    def read(task):
        expected, path = task
        with np.load(path, allow_pickle=False) as data:
            PROFILES[DEFAULT].check(data)
            if int(data["seed"]) != expected or str(data["revision"]) != teacher.REVISION:
                raise ValueError(f"Invalid training cache: {path}")
            return dict(data)

    directory = root / PROFILES[DEFAULT].teacher_dir()
    config = json.loads((directory / "agent.json").read_text())
    groups = torch.tensor(config["model"]["policy_kind_group"])
    with np.load(directory / "agent.npz", allow_pickle=False) as z:
        weights = torch.from_numpy(z["w_pi.weight"]) / config["model"]["d_model"] ** 0.5
    x = torch.from_numpy(np.concatenate([read(t)["context"] for t in tasks[:-holdout]])).to(device)
    # Supervise all three projections at each state, including infrequent screens.
    # Only the training pass uses the teacher's policy weights.
    left, right = fit(x, x @ weights.to(device), rank)
    model = GroupedHead(groups, left.cpu(), right.cpu())
    metrics = agreement(map(read, tasks[-holdout:]), PolicyHead.load(source), model, weights)
    metrics.update(
        device=torch.cuda.get_device_name(device) if x.is_cuda else "cpu",
        episodes=episodes,
        holdout=holdout,
        seed=seed,
        rank=rank,
        training_choices=len(x),
    )
    model.save(folder / "grouped.npz")
    (folder / "training.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument("--output", type=Path, default=Path("runs/solo/ironclad"))
    parser.add_argument("--episodes", type=positive, default=20)
    parser.add_argument("--holdout", type=positive, default=4)
    parser.add_argument("--rank", type=positive, default=224)
    parser.add_argument("--workers", type=positive, default=6)
    parser.add_argument("--seed", type=seed_value, default=98602)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(
        args.teacher,
        args.output,
        args.episodes,
        args.holdout,
        args.seed,
        args.rank,
        args.workers,
        args.device,
        args.reuse,
    )
