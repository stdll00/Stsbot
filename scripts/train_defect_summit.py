"""Train an A0 Act 3 boss evaluator from the Defect's paired City reward trials."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games
from torch.nn import functional as F

from scripts.defect_city import read, validate
from scripts.train_city import balanced_weights, fold_of
from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.defect_boss import MODELS
from stsbot.a20.environment import Runs, config_for

SOURCE = Path("experiments/defect-city")


def collect(groups):
    """One observation per turn, before the first choice. Replay every card and skip."""
    schema = Runs(1, 0, character="defect", ascension=0).schema
    features = TurnFeatures(schema)
    s = features.s
    combat = schema.code("decision_kind", "COMBAT_TURN")
    boss = schema.code("room_symbol", "BOSS")
    examples, outcomes = [], []
    fights = 0
    for start in range(0, len(groups), 12):
        batch = [(g, b) for g in groups[start : start + 12] for b in g["branches"]]
        offsets = np.cumsum([0] + [len(b["actions"]) for _, b in batch])
        obs = schema.alloc_rows(int(offsets[-1]), (*features.tables, "mask", "relics"))
        replay_games(
            config_for("defect", ascension=0),
            [g["game_seed"] for g, _ in batch],
            [a for _, b in batch for a in b["actions"]],
            offsets,
            None,
            obs,
            num_threads=4,
            prefix=[a for g, b in batch for a in g["actions"] + [b["action"]]],
            prefix_offsets=np.cumsum([0] + [len(g["actions"]) + 1 for g, _ in batch]),
        )
        fresh = []
        for i, (group, branch) in enumerate(batch):
            state = obs["scalars"][offsets[i] : offsets[i + 1]]
            turns = np.flatnonzero(
                (state[:, s["floor"]] == 50)
                & (state[:, s["room_kind"]] == boss)
                & (state[:, s["decision_kind"]] == combat)
            )
            if not len(turns):
                if branch["clear"]:
                    raise ValueError("Missing Act 3 boss fight")
                continue
            first = turns[np.r_[True, np.diff(state[turns, s["turn"]]) != 0]]
            fresh.extend(offsets[i] + first)
            # HP at the last recorded decision is an auxiliary target, never an input.
            hp = int(state[-1, s["hp"]]) if branch["clear"] else 0
            outcomes.extend([(group["game_seed"], branch["clear"], hp)] * len(first))
            fights += 1
        if fresh:
            examples.append(features(obs, np.asarray(fresh)).astype(np.float16))
    if not examples:
        raise ValueError("No A0 boss turns")
    print(f"{fights} fights, {len(outcomes)} turns", flush=True)
    return np.concatenate(examples), np.asarray(outcomes, dtype=np.int64)


def fit(x, outcomes, device, output, *, reference=True):
    """Split and weight by Neow start so siblings and long fights stay together."""
    seed, clear, hp = outcomes.T
    targets = np.column_stack([clear, hp.clip(0, 80) / 80, (hp >= 35) * clear])
    split = np.array([fold_of(int(p)) for p in seed])
    torch.manual_seed(237731)
    # Exclude near-constant columns using only the training fold.
    columns = np.flatnonzero(x[split == "fit"].astype(np.float32).std(0) > 0.015)
    net = TurnValue(columns).to(device)

    for fold in ("fit", "dev", "test"):
        sel = split == fold
        print(fold, len(np.unique(seed[sel])), "parents,", sel.sum(), "turns")

    def samples(fold, selected=columns):
        sel = split == fold
        weights = balanced_weights([seed[sel]])
        return [
            torch.as_tensor(a, device=device, dtype=torch.float32)
            for a in (x[sel][:, selected], targets[sel], weights)
        ]

    @torch.inference_mode()
    def brier(model, sample):
        vx, vy, weights = sample
        model.eval()
        p = torch.cat([model.net(b).sigmoid()[:, 0] for b in vx.split(4096)])
        return float(((p - vy[:, 0]).square() * weights).mean())

    inputs, labels, weights = samples("fit")
    dev = samples("dev")
    scale = labels.new_tensor([1, 0.45, 0.3])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20, eta_min=0.0001)
    best = float("inf")
    for epoch in range(20):
        net.train()
        for ix in torch.randperm(len(inputs), device=device).split(512):
            loss = F.binary_cross_entropy_with_logits(
                net.net(inputs[ix]), labels[ix], weight=weights[ix, None] * scale
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        score = brier(net, dev)
        if score < best:
            best = score
            net.save(output)
            print(f"Epoch {epoch + 1}, dev Brier {best:.6f}", flush=True)
    test = samples("test")
    score = brier(TurnValue.load(output).to(device), test)
    if not reference:
        print(f"Test Brier: {score:.6f}")
        return
    previous = TurnValue.load(MODELS / "planner" / "double.npz")
    reference = samples("test", previous.columns.numpy())
    print(f"Test Brier: A0 {score:.6f}, A20 {brier(previous.to(device), reference):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups = validate(read(SOURCE / "parents.jsonl.gz"), read(SOURCE / "trials.jsonl.gz"))
    fit(*collect(groups), args.device, args.output)


if __name__ == "__main__":
    main()
