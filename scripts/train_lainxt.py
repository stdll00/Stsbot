"""Distil the three frozen out-of-combat teachers on Stsbot's own public states."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.lainxt_runs import BATCH, EXPERIMENT, ROOT, TRAIN
from scripts.lainxt_teacher import REVISION, Teacher
from scripts.model_versions import MODELS
from stsbot.a20.environment import Runs
from stsbot.a20.ooc import KINDS, Distilled, Screens, inputs
from stsbot.a20.student import Student


def fit(samples, targets, indices, split, epochs):
    torch.manual_seed(TRAIN)
    x = inputs(samples)
    teacher = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=-1e9)
    assert torch.equal(teacher == -1e9, x[1] < 0)
    labels = teacher.softmax(1)
    train = torch.where(torch.tensor(indices) < split)[0]
    val = torch.where(torch.tensor(indices) >= split)[0]
    kinds = torch.tensor([s[0] for s in samples])
    model = Distilled()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in train[torch.randperm(len(train))].split(256):
            pred = model(*(v[idx] for v in x))
            loss = F.cross_entropy(pred, labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            model.eval()
            logits = model(*(v[val] for v in x))
            kl = F.kl_div(logits.log_softmax(1), labels[val], reduction="batchmean").item()
            if kl < best:
                best = kl
                selected = copy.deepcopy(model)
                values, picks = logits.softmax(1).topk(2, dim=1)
                correct = picks[:, 0] == labels[val].argmax(1)
                stats = {"epoch": epoch, "validation_kl": kl, "screens": {}}
                for k, name in enumerate(KINDS):
                    rows = kinds[val] == k
                    apply = rows & (values[:, 0] - values[:, 1] >= model.margin[k])
                    stats["screens"][name] = {
                        "training": int((kinds[train] == k).sum()),
                        "validation": int(rows.sum()),
                        "agree": int(correct[rows].sum()),
                        "confident": int(apply.sum()),
                        "confident_agree": int(correct[apply].sum()),
                    }
    return selected, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("character", choices=["silent", "defect", "watcher"])
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args()
    ch = args.character
    if args.episodes < 2 * BATCH or args.episodes % BATCH or args.epochs < 1:
        p.error("Need at least two complete batches and one epoch")
    torch.set_num_threads(1)
    teacher = Teacher(ch, Screens(Runs(1, 0, character=ch).schema))
    samples, targets, indices = [], [], []
    for start in range(0, args.episodes, BATCH):
        with np.load(ROOT / ch / f"batch-{start}.npz") as z:
            rows, y, idx = teacher.targets(dict(z))
        samples.extend(rows)
        targets.extend(y)
        indices.extend(idx)
        print(ch, start, len(rows), flush=True)
    split = args.episodes - BATCH
    model = Student.load(MODELS[ch], ch)
    model.ooc, stats = fit(samples, targets, indices, split, args.epochs)
    stats.update(
        character=ch,
        base=MODELS[ch].as_posix(),
        teacher=REVISION,
        train_runs=split,
        validation_runs=BATCH,
        margin=[round(float(m), 4) for m in model.ooc.margin],
    )
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    path = Path("models/a20") / ch / "lainxt.npz"
    model.save(path)
    saved = Student.load(path, ch)
    assert all(torch.equal(v, saved.state_dict()[k]) for k, v in model.state_dict().items())
    text = json.dumps(stats, indent=2)
    (EXPERIMENT / f"{ch}.json").write_text(text + "\n")
    print(ch, text, flush=True)


if __name__ == "__main__":
    main()
