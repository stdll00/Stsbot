"""Fit a regularized paired ranking model on public state differences."""

from collections import Counter

import numpy as np
import torch

from stsbot.a20.heart_value import FEATURES, PRIOR, SCALE, ValueModel

from .battles import phase


def encode(example):
    """Sparse, auditable training rows. Metadata is excluded from model features."""
    record, pairs = example
    return dict(
        record,
        pairs=[
            [turn, [[int(i), float(delta[i])] for i in np.flatnonzero(delta)]]
            for turn, delta in pairs
        ],
    )


def matrix(rows, focus):
    counts = Counter()
    for row in rows:
        counts[row["seed"]] += len(row["pairs"])
    if not sum(counts.values()):
        raise ValueError("No matched winning and losing states to learn from")
    x = np.zeros((sum(counts.values()), len(FEATURES)))
    weights = np.empty(len(x))
    i = 0
    for row in rows:
        for turn, sparse in row["pairs"]:
            for index, value in sparse:
                x[i, index] = value
            # A seed with many winning variations still gets only one vote.
            weights[i] = (2.5 if phase(turn) == focus else 1) / counts[row["seed"]]
            i += 1
    return x, weights


def fit(rows, character, search, *, focus=None, penalty=1.0, parent=None):
    """Bradley-Terry preference likelihood, with a prior for rare features.

    Continue from the parent, retaining earlier examples so a newly discovered
    path cannot erase the evidence for earlier decisions.
    """
    x, w = matrix(rows, focus)
    active = np.flatnonzero(x.any(0))
    features = torch.from_numpy(x[:, active] / 100)
    prior = torch.from_numpy(PRIOR[active])
    scale = torch.from_numpy(SCALE[active])
    weight = torch.from_numpy(w)
    initial = parent.weights if parent else PRIOR
    offset = torch.nn.Parameter(torch.from_numpy((initial[active] - PRIOR[active]) / SCALE[active]))
    optimizer = torch.optim.LBFGS(
        [offset], max_iter=80, line_search_fn="strong_wolfe", tolerance_change=1e-10
    )

    def objective():
        optimizer.zero_grad()
        odds = features @ (prior + scale * offset)
        loss = weight @ torch.nn.functional.softplus(-odds) + penalty * offset.square().sum() / 2
        loss.backward()
        return loss

    before = float(objective().detach())
    optimizer.step(objective)
    after = float(objective().detach())
    if not 0 <= after <= before + 1e-8:
        raise ValueError("Fitting did not converge")
    weights = initial.copy()
    weights[active] = (prior + scale * offset).detach().numpy()
    model = ValueModel(character, weights, search)
    return model, {
        "fights": len({r["seed"] for r in rows if r["pairs"]}),
        "pairs": len(x),
        "features": len(active),
        "initial_loss": round(before, 6),
        "loss": round(after, 6),
        "pair_accuracy": round(float(np.average(x @ weights > 0, weights=w)), 6),
    }
