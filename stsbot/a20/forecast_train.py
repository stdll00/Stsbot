"""Learn combat values and a standalone policy from one character's adaptive runs."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, replay_games, train_seed
from torch.nn import functional as F

from ..cli import positive, seed_value
from .apprentice import collect_from, examples
from .characters import PROFILES, SEARCH_CHARACTERS
from .environment import Runs, config_for
from .forecast import FightFeatures, Forecast
from .imitate import agreement, batches
from .paired_train import weights
from .student import Choices, Student
from .tactics import VERB


def training_observations(record, character, schema, tables):
    PROFILES[character].check(record)
    actions = np.asarray(record["actions"])
    if (
        record["seed"] & EVAL_BIT
        or actions.dtype.kind not in "iu"
        or ((actions < 0) | (actions >= len(VERB))).any()
    ):
        raise ValueError("Invalid training game")
    obs = schema.alloc_rows(len(actions), tables=["mask", *tables])
    check = replay_games(
        config_for(character),
        [record["seed"]],
        actions,
        [0, len(actions)],
        None,
        obs,
        num_threads=1,
    )
    if (
        check["status"][0]
        or check["t"][0] != len(actions)
        or not check["terminated"][0]
        or check["truncated"][0]
        or schema.enums["outcome"][check["outcome"][0]] != record["outcome"]
        or not obs["mask"][np.arange(len(actions)), actions].all()
    ):
        raise ValueError("Invalid training replay")
    return obs


def targets(obs, actions, schema, final_hp=-20):
    """Label only the first combat decision of a turn. Never cross a fight boundary."""
    state = obs["scalars"]
    turn = state[:, schema.col("scalars", "turn")]
    hp = state[:, schema.col("scalars", "hp")].astype(float)
    combat = state[:, schema.col("scalars", "decision_kind")] == schema.code(
        "decision_kind", "COMBAT_TURN"
    )
    rows = np.flatnonzero(combat & (turn > np.r_[0, turn[:-1]]))
    ends = np.r_[np.flatnonzero(turn == 0), len(turn)]
    stop = ends[np.searchsorted(ends, rows)]
    # Value saved potions at five HP. Charge an additional 20 for losing the fight
    # so dying at low HP does not look cheaper than surviving with a larger loss.
    used = np.r_[0, np.cumsum(VERB[actions] == "USE_POTION")]
    cost = hp[rows] - np.r_[hp, final_hp][stop] + 5 * (used[stop] - used[rows])
    return rows, cost / 10


def dataset(records, character):
    schema = Runs(1, 0, character=character).schema
    encode = FightFeatures(schema)
    x, y = [], []
    for record in records:
        obs = training_observations(record, character, schema, encode.tables)
        final_hp = record["hp"] if record["outcome"] == "VICTORY" else -20
        rows, cost = targets(obs, record["actions"], schema, final_hp)
        x.append(encode(obs, rows))
        y.append(cost)
    return torch.from_numpy(np.concatenate(x)), torch.tensor(np.concatenate(y), dtype=torch.float32)


def fit(train, validation, epochs, device):
    x, y = (v.to(device) for v in train)
    vx, vy = (v.to(device) for v in validation)
    model = Forecast(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x), device=device).split(512):
            loss = F.smooth_l1_loss(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            mae = float((model(vx) - vy).abs().mean()) * 10
        if not np.isfinite(mae):
            raise RuntimeError("Non-finite validation error")
        if not history or mae < min(history):
            best = deepcopy(model).cpu().eval()
        history.append(mae)
    return best, {
        "device": torch.cuda.get_device_name(device) if x.is_cuda else "cpu",
        "train_turns": len(x),
        "validation_turns": len(vx),
        "constant_mae": float((vy - y.median()).abs().mean()) * 10,
        "validation_mae": history,
        "best_epoch": int(np.argmin(history)) + 1,
    }


def fit_policy(model, records, holdout, epochs, device):
    """Give more weight to games that went further. No rollouts at inference time."""
    seen = set()
    train = examples(records[:-holdout], model.character, seen)
    validation = examples(records[-holdout:], model.character, seen)
    initial = agreement(model, validation)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    scale = weights(train, model.character)
    importance = torch.tensor(
        [1.0 + 0.5 * (r["act"] >= 2) + 2 * (r["act"] >= 3) for r in records[:-holdout]]
    )
    lengths = torch.tensor([len(r["actions"]) for r in records[:-holdout]])
    scale *= importance.repeat_interleave(lengths)
    scale = (scale / scale.mean()).to(device)
    chosen = train.chosen.to(device)
    x = Choices(*(v.to(device) for v in train.x))
    sizes = (train.x.actions >= 0).sum(1)
    results = {}
    best = None
    for epoch in range(1, epochs + 1):
        for idx in batches(train.x, batch_size=512):
            width = int(sizes[idx].max())
            b = idx.to(device)
            batch = Choices(x.state[b], x.moves[b, :width], x.ids[b, :width], x.actions[b, :width])
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, chosen[b], reduction="none")
            optimizer.zero_grad()
            (loss * scale[b]).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        if epoch in (2, epochs):
            candidate = deepcopy(model).cpu().eval()
            results[epoch] = agreement(candidate, validation)
            if results[epoch][1] >= max(multi for _, multi in results.values()):
                best = candidate
                selected = epoch
    return best, {
        "device": torch.cuda.get_device_name(device) if x.state.is_cuda else "cpu",
        "training_choices": len(chosen),
        "validation_choices": len(validation.chosen),
        "initial_agreement": initial,
        "agreement": results,
        "best_epoch": selected,
    }


def train(folder, character, episodes, holdout, epochs, seed, device, reuse, policy_epochs=8):
    if not 0 < holdout < episodes:
        raise ValueError("Need separate training and validation runs")
    torch.manual_seed(seed)
    path = folder / "games.jsonl"
    source = Path("models/a20") / character / "paired.npz"
    model = Student.load(source, character)
    if not reuse:
        collect_from(path, model, "adaptive", episodes, seed, batch=32)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != episodes or any(
        r["teacher"] != "adaptive" or r["seed"] != int(train_seed(seed, 0, i))
        for i, r in enumerate(records)
    ):
        raise ValueError("Unexpected training seeds or teacher")
    model.forecast, metrics = fit(
        dataset(records[:-holdout], character),
        dataset(records[-holdout:], character),
        epochs,
        device,
    )
    # Selected on separate development runs before the final paired comparison.
    model.forecast.scale = 0.85 if character == "defect" else 0.5
    model.save(folder / "forecast.npz")
    # Keep the policy independent of value training and its random minibatch order.
    torch.manual_seed(seed + 3)
    policy, metrics["policy"] = fit_policy(
        Student.load(source, character), records, holdout, policy_epochs, device
    )
    policy.forecast = model.forecast
    policy.save(folder / "individual.npz")
    metrics.update(
        character=character,
        seed=seed,
        episodes=episodes,
        holdout=holdout,
        scale=model.forecast.scale,
    )
    (folder / "training.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", choices=SEARCH_CHARACTERS, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=seed_value, default=98601)
    parser.add_argument("--episodes", type=positive, default=384)
    parser.add_argument("--holdout", type=positive, default=32)
    parser.add_argument("--epochs", type=positive, default=24)
    parser.add_argument("--policy-epochs", type=positive, default=8)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(
        args.output or Path("runs/solo") / args.character,
        args.character,
        args.episodes,
        args.holdout,
        args.epochs,
        args.seed,
        args.device,
        args.reuse,
        args.policy_epochs,
    )
