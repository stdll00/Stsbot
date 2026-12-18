"""Distil action preferences into a new policy on a frozen public-state encoder."""

from dataclasses import dataclass

import numpy as np
import torch
from sts_env import EVAL_BIT
from torch import nn

from .characters import DEFAULT, PROFILES
from .teacher import REVISION

TIE = 1e-4


class GroupedHead(nn.Module):
    """Separate low-rank projections for combat, rewards and other decisions."""

    def __init__(self, groups, left, right):
        super().__init__()
        self.register_buffer("groups", groups)
        self.register_buffer("left", left)
        self.register_buffer("right", right)

    @torch.no_grad()
    def pick(self, screen, context, moves, ids, combat):
        group = 0 if combat else int(self.groups[screen])
        weights = (torch.from_numpy(context) @ self.left[group]) @ self.right[group]
        scores = (torch.from_numpy(moves) @ weights).numpy()
        return int(ids[scores >= scores.max() - TIE].min())

    def save(self, path):
        with path.open("wb") as f:
            np.savez_compressed(
                f,
                character=DEFAULT,
                revision=REVISION,
                **{k: v.cpu().numpy() for k, v in self.state_dict().items()},
            )

    @classmethod
    def load(cls, z):
        PROFILES[DEFAULT].check(z)
        if str(z["revision"]) != REVISION:
            raise ValueError("Incompatible backbone revision")
        return cls(*(torch.from_numpy(z[k]) for k in ("groups", "left", "right"))).eval()


@dataclass
class Examples:
    context: torch.Tensor
    moves: torch.Tensor
    scores: torch.Tensor
    screen: torch.Tensor
    owner: torch.Tensor  # index of the decision each legal move belongs to
    starts: torch.Tensor
    chosen: torch.Tensor


def load_examples(paths, seen, character=DEFAULT):
    games = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            game = dict(archive)
        PROFILES[character].check(game)
        seed = int(game["seed"])
        if seed & EVAL_BIT or seed in seen:
            raise ValueError(f"Duplicate or evaluation seed in {path}")
        seen.add(seed)
        games.append(game)
    return stack_examples(games)


def stack_examples(games):
    def stack(name):
        return torch.from_numpy(np.concatenate([g[name] for g in games]))

    sizes = stack("sizes").long()
    starts = sizes.cumsum(0) - sizes
    owner = torch.arange(len(sizes)).repeat_interleave(sizes)
    moves = stack("moves")
    scores = stack("scores")
    # Only differences between choices in the same state affect play.
    sums = torch.zeros(len(sizes), moves.size(1)).index_add_(0, owner, moves)
    moves -= (sums / sizes[:, None])[owner]
    scores -= (torch.zeros(len(sizes)).index_add_(0, owner, scores) / sizes)[owner]
    return Examples(
        stack("context"),
        moves,
        scores,
        stack("screens").long(),
        owner,
        starts,
        starts + stack("chosen"),
    )


class PolicyHead(nn.Module):
    """A regularized scorer per decision type plus a rank-48 contextual correction."""

    def __init__(self, screens=16, width=256, rank=48):
        super().__init__()
        self.register_buffer("base", torch.zeros(screens, width))
        self.register_buffer("center", torch.zeros(width))
        self.adjust = nn.Sequential(
            nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False)
        )
        nn.init.zeros_(self.adjust[-1].weight)

    def forward(self, screen, context):
        return self.base[screen] + self.adjust(context - self.center)

    @torch.no_grad()
    def initialize(self, data):
        self.center.copy_(data.context.mean(0))
        eye = torch.eye(self.base.size(1), dtype=torch.float64)

        def ridge(x, y, weight, prior=0.0):
            return torch.linalg.solve(x.T @ x + weight * eye, x.T @ y + weight * prior)

        x, y = data.moves.double(), data.scores.double()
        shared = ridge(x, y, 10)
        # Shrink rare screens back towards the common scorer.
        screen = data.screen[data.owner]
        for kind, weights in enumerate(self.base):
            keep = screen == kind
            weights.copy_(ridge(x[keep], y[keep], 30, shared))

    @torch.no_grad()
    def pick(self, screen, context, moves, ids):
        w = self(screen, torch.from_numpy(context))
        scores = (torch.from_numpy(moves) @ w).numpy()
        return int(ids[scores >= scores.max() - TIE].min())

    def save(self, path, character=DEFAULT):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez_compressed(
                f,
                revision=REVISION,
                character=character,
                **{k: v.numpy() for k, v in self.state_dict().items()},
            )

    @classmethod
    def load(cls, path, character=DEFAULT):
        model = cls()
        with np.load(path, allow_pickle=False) as z:
            PROFILES[character].check(z)
            if str(z["revision"]) != REVISION:
                raise ValueError("Incompatible backbone revision")
            model.load_state_dict(
                {k: torch.from_numpy(z[k]) for k in z.files if k not in ("revision", "character")}
            )
        return model.eval()


@torch.no_grad()
def validate(model, data):
    weight = model(data.screen, data.context)
    scores = (weight[data.owner] * data.moves).sum(1).numpy()
    starts = data.starts.numpy()
    maxima = np.maximum.reduceat(scores, starts)
    ids = np.where(scores >= maxima[data.owner.numpy()] - TIE, np.arange(len(scores)), len(scores))
    predictions = np.minimum.reduceat(ids, starts)
    return float(np.mean(predictions == data.chosen.numpy()))


def train(paths, output, holdout, epochs, seed, character=DEFAULT):
    if not 0 < holdout < len(paths):
        raise ValueError("Need distinct training and validation runs")
    torch.manual_seed(seed)
    seen = set()
    data = load_examples(paths[:-holdout], seen, character)
    validation = load_examples(paths[-holdout:], seen, character)
    model = PolicyHead()
    model.initialize(data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    target = data.scores - (model.base[data.screen[data.owner]] * data.moves).sum(1)
    context = data.context - model.center
    print("epoch,train_choices,validation_choices,validation_agreement", flush=True)
    for epoch in range(epochs + 1):
        if epoch:
            for idx in torch.randperm(len(target)).split(2048):
                weights = model.adjust(context[data.owner[idx]])
                predicted = (weights * data.moves[idx]).sum(1)
                loss = (predicted - target[idx]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
        print(
            f"{epoch},{len(data.starts)},{len(validation.starts)},{validate(model, validation):.5f}",
            flush=True,
        )
    model.save(output, character)
    return model.eval()
