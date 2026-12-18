"""Replay complete games and distil the teacher's policy over legal moves."""

from dataclasses import dataclass

import numpy as np
import torch
from sts_env import EVAL_BIT, layout, replay_games
from torch.nn import functional as F

from .characters import DEFAULT, PROFILES
from .environment import Runs, config_for
from .student import TABLES, Choices, Encoder, Student
from .teacher import REVISION


@dataclass
class Examples:
    x: Choices
    chosen: torch.Tensor
    targets: torch.Tensor


def replay_observations(path, schema, tables, character=DEFAULT):
    with np.load(path, allow_pickle=False) as demo:
        PROFILES[character].check(demo)
        seed = int(demo["seed"])
        outcome = str(demo["outcome"])
        actions, logits = demo["actions"], demo["logits"]
        if str(demo["revision"]) != REVISION or seed & EVAL_BIT:
            raise ValueError(f"Unexpected teacher or evaluation seed in {path}")
    n = len(actions)
    obs = schema.alloc_rows(n, tables=tables)
    result = replay_games(config_for(character), [seed], actions, [0, n], None, obs, num_threads=1)
    if (
        result["status"][0]
        or result["t"][0] != n
        or not result["terminated"][0]
        or result["truncated"][0]
        or schema.enums["outcome"][result["outcome"][0]] != outcome
        or not np.isfinite(logits).all()
        or not np.array_equal(obs["mask"] != 0, logits > -1e8)
        or not obs["mask"][np.arange(n), actions].all()
    ):
        raise ValueError(f"Teacher replay mismatch in {path}")
    return seed, obs, actions, logits


def replay(path, schema, encode):
    seed, obs, actions, logits = replay_observations(path, schema, TABLES, encode.character)
    x = encode(obs)
    chosen = (x.actions == torch.from_numpy(actions)[:, None]).long().argmax(1)
    scores = torch.from_numpy(logits).gather(1, x.actions.clamp_min(0))
    scores = scores.masked_fill(x.actions < 0, -1e9)
    # Soften the logits for alternatives. Preserve the teacher's greedy tie-breaking as well.
    targets = 0.65 * F.softmax(scores / 1.5, dim=1) + 0.35 * F.one_hot(chosen, scores.size(1))
    return seed, Examples(x, chosen, targets)


def dataset(paths, seen, character=DEFAULT):
    schema = Runs(1, 0, character=character).schema
    encode = Encoder(schema, character)
    games = []
    for path in paths:
        seed, examples = replay(path, schema, encode)
        if seed in seen:
            raise ValueError(f"Duplicate seed in {path}")
        seen.add(seed)
        games.append(examples)
    x = Choices.cat([g.x for g in games])
    return Examples(
        x,
        torch.cat([g.chosen for g in games]),
        torch.cat([F.pad(g.targets, (0, x.actions.size(1) - g.targets.size(1))) for g in games]),
    )


def batches(x, batch_size=256):
    # Bucket by the number of choices to avoid doing most of the work on padding.
    sizes = (x.actions >= 0).sum(1)
    indices = torch.randperm(len(sizes))
    indices = indices[sizes[indices].argsort(stable=True)]
    groups = indices.split(batch_size)
    for k in torch.randperm(len(groups)):
        yield groups[k]


@torch.no_grad()
def agreement(model, data):
    correct = torch.empty_like(data.chosen, dtype=torch.bool)
    for idx in batches(data.x):
        logits, _ = model(data.x.take(idx))
        correct[idx] = logits.argmax(1) == data.chosen[idx]
    multi = (data.x.actions >= 0).sum(1) > 1
    return float(correct.float().mean()), float(correct[multi].float().mean())


def imitate(directory, output, episodes, holdout, epochs, seed, character=DEFAULT):
    if not 0 < holdout < episodes:
        raise ValueError("Need at least one training and one held-out run")
    torch.manual_seed(seed)
    paths = [directory / f"{i:06d}.npz" for i in range(episodes)]
    seen = set()
    train = dataset(paths[:-holdout], seen, character)
    validation = dataset(paths[-holdout:], seen, character)
    return fit(train, validation, output, epochs, character)


def fit(train, validation, output, epochs, character, tactical=False):
    model = Student(train.x.state.size(1), train.x.moves.size(2), character, tactical)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0003)
    print("epoch,train_steps,held_out_steps,loss,agreement,multi_choice_agreement", flush=True)
    # Potion use is rare. Give these decisions extra weight, along with the early
    # floors where a new policy spends most of its time.
    actions = train.x.engine_actions(train.chosen)
    uses_potion = torch.from_numpy(
        (actions >= layout.USE_POTION_BASE) & (actions < layout.DISCARD_POTION_BASE)
    )
    weights = (1.0 + (train.x.state[:, 0] == 0.25)) * (1.0 + 3.0 * uses_potion)
    weights /= weights.mean()
    for epoch in range(1, epochs + 1):
        total = 0
        for idx in batches(train.x):
            logits, _ = model(train.x.take(idx))
            losses = F.cross_entropy(logits, train.targets[idx, : logits.size(1)], reduction="none")
            loss = (losses * weights[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        acc, multi = agreement(model, validation)
        n = len(train.chosen)
        print(
            f"{epoch},{n},{len(validation.chosen)},{total / n:.5f},{acc:.5f},{multi:.5f}",
            flush=True,
        )
    model.save(output)
    return model.eval()
