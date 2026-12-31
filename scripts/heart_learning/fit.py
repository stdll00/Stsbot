"""Fit a regularized paired ranking model on public state differences."""

from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from stsbot.a20.heart_limits import SCALES as LIMITS
from stsbot.a20.heart_value import FEATURES, POWER, PRIOR, SCALE, ValueModel, turn_position

from .battles import phase
from .files import digest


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


def matrix(rows, focus, *, turns=False, limits=False):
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
    if turns:
        # Both sides of a contrast are on the same turn. Never derive this
        # covariate from the eventual duration or outcome of either trajectory.
        t = np.array([turn for r in rows for turn, _ in r["pairs"]])
        x = np.column_stack((x, x[:, :POWER] * turn_position(t)[:, None]))
    if limits:
        if not turns or any(len(r["pairs"]) != len(r["margins"]) for r in rows):
            raise ValueError("Public margins require matched turn comparisons")
        extra = np.asarray([v for r in rows for v in r["margins"]])
        if extra.shape != (len(x), len(LIMITS)) or not np.isfinite(extra).all():
            raise ValueError("Invalid public margins")
        x = np.column_stack((x, extra))
    return x, weights


def fit_actions(forks, focus, penalty, parent, *, matched=False):
    """A separate logistic head for choices, including forks with no later shared turn."""
    counts = Counter(row["seed"] for row in forks for _ in row["pairs"])
    contrasts = [
        (delta, (2.5 if phase(turn) == focus else 1) / counts[row["seed"]])
        for row in forks
        for turn, delta in row["pairs"]
    ]
    if not contrasts:
        raise ValueError("No legal contrasting actions")
    names = sorted({k for delta, _ in contrasts for k in delta})
    x = torch.tensor([[d.get(k, 0.0) for k in names] for d, _ in contrasts], dtype=torch.float64)
    w = torch.tensor([weight for _, weight in contrasts], dtype=torch.float64)
    initial = (parent.actions if parent else None) or {}
    beta = torch.nn.Parameter(
        torch.tensor([initial.get(k, 0.0) for k in names], dtype=torch.float64)
    )
    optimizer = torch.optim.LBFGS(
        [beta], max_iter=80, line_search_fn="strong_wolfe", tolerance_change=1e-10
    )

    def objective():
        optimizer.zero_grad()
        loss = w @ torch.nn.functional.softplus(-(x @ beta)) + penalty * beta.square().sum() / 2
        loss.backward()
        return loss

    before = float(objective().detach())
    optimizer.step(objective)
    after = float(objective().detach())
    if not 0 <= after <= before + 1e-8:
        raise ValueError("Action preference fit did not converge")
    weights = dict(zip(names, beta.detach().tolist(), strict=True))
    support = Counter()
    if matched:
        from stsbot.a20.heart_action import pair_key

        for delta, _ in contrasts:
            prior = [k for k, v in delta.items() if k.startswith("action/") and v < 0]
            alternative = [k for k, v in delta.items() if k.startswith("action/") and v > 0]
            # Two copies of the same card can differ only in cost or upgrade.
            if prior and alternative:
                support[pair_key(prior[0], alternative[0])] += 1
        weights.update(support)
    return weights, {
        "fights": len(counts),
        "pairs": len(contrasts),
        "features": len(names),
        **({"supported_pairs": len(support)} if matched else {}),
        "initial_loss": round(before, 6),
        "loss": round(after, 6),
    }


def fit(
    rows,
    character,
    search,
    *,
    focus=None,
    penalty=1.0,
    parent=None,
    forks=None,
    fixed=False,
    middle=None,
    partial_rows=None,
    study_penalty=False,
    turns=False,
    study_limits=False,
    limits=False,
):
    """Bradley-Terry preference likelihood, with a prior for rare features.

    Continue from the parent, retaining earlier examples so a newly discovered
    path cannot erase the evidence for earlier decisions.
    """
    if turns and (partial_rows is not None or study_penalty):
        raise ValueError("Turn effects require the pooled training targets")
    if (limits or study_limits) and (
        character != "watcher" or not turns or (limits and study_limits)
    ):
        raise ValueError("Public margins require a turn-dependent Watcher model")
    if study_penalty and (
        fixed or focus or partial_rows is not None or search.advice or penalty != 1
    ):
        raise ValueError("Regularization comparisons require the pooled state model")
    if fixed and partial_rows is not None:
        raise ValueError("Cannot fit within-turn weights in a fixed comparison")
    if middle is not None:
        if not fixed or parent is None or parent.character != character or parent.search != search:
            raise ValueError("A phase comparison requires the unchanged parent")
        return replace(parent, middle=middle), {"fixed_state_weights": True, "pairs": 0}
    actions, extra = None, {}
    if search.advice:
        actions, extra["actions"] = fit_actions(
            forks or [], focus, penalty, parent, matched=search.matched
        )
    if fixed:
        if not parent or parent.character != character:
            raise ValueError("Missing state evaluation for controlled comparison")
        return replace(parent, weights=parent.weights.copy(), search=search, actions=actions), {
            "fixed_state_weights": True,
            "pairs": 0,
            **extra,
        }
    initial = parent.weights if parent else PRIOR
    partial = None
    if partial_rows is not None:
        # When splitting a pooled fit for the first time, do not carry weights
        # from the opposite task for features absent from one of the matrices.
        previous = parent.partial if parent else None
        if previous is None:
            initial = previous = PRIOR
        partial, extra["partial"] = fit_states(partial_rows, focus, penalty, previous)
    slopes = None
    if turns:
        previous = parent.turn_weights if parent else None
        initial = np.concatenate([initial, previous if previous is not None else np.zeros(POWER)])
    if limits:
        previous = parent.limit_weights if parent else None
        initial = np.concatenate(
            [initial, previous if previous is not None else np.zeros(len(LIMITS))]
        )
    weights, stats = fit_states(rows, focus, penalty, initial, turns=turns, limits=limits)
    margins = None
    if limits:
        weights, margins = weights[: -len(LIMITS)], weights[-len(LIMITS) :]
    if turns:
        weights, slopes = weights[:-POWER], weights[-POWER:]
    if study_limits:
        extra["limit_comparison"] = compare_limits(rows, penalty)
    if study_penalty:
        comparison = extra["regularization"] = compare_penalties(rows)
        # Use the same penalty and fight partitions for both representations.
        control = preferred_penalty(comparison["choices"], penalty)
        trial = compare_penalties(rows, grid=(control["penalty"],), turns=True)["choices"][0]
        extra["turn_comparison"] = {"before": control, "after": trial}
    model = ValueModel(
        character,
        weights,
        search,
        actions,
        parent.middle if parent else None,
        partial,
        slopes,
        margins,
    )
    return model, {**stats, **extra}


def fit_states(rows, focus, penalty, initial=None, *, turns=False, limits=False):
    x, w = matrix(rows, focus, turns=turns, limits=limits)
    weights, stats = solve_states(x, w, penalty, initial, turns=turns, limits=limits)
    return weights, {"fights": len({r["seed"] for r in rows if r["pairs"]}), **stats}


def solve_states(x, w, penalty, initial=None, *, turns=False, limits=False):
    """Fit a weighted matrix. The caller determines which fights supply the rows."""
    center, scales = PRIOR, SCALE
    if turns:
        # Stronger shrinkage for the 16 additional slopes. The intercepts
        # still use the same prior and penalty as the time-independent model.
        center = np.concatenate([PRIOR, np.zeros(POWER)])
        scales = np.concatenate([SCALE, 0.3 * SCALE[:POWER]])
    if limits:
        center = np.concatenate([center, np.zeros(len(LIMITS))])
        scales = np.concatenate([scales, list(LIMITS.values())])
    if initial is None:
        initial = center
    active = np.flatnonzero(x.any(0))
    features = torch.from_numpy(x[:, active] / 100)
    prior = torch.from_numpy(center[active])
    scale = torch.from_numpy(scales[active])
    weight = torch.from_numpy(w)
    offset = torch.nn.Parameter(
        torch.from_numpy((initial[active] - center[active]) / scales[active])
    )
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
    return weights, {
        "pairs": len(x),
        "features": len(active),
        "initial_loss": round(before, 6),
        "loss": round(after, 6),
        "pair_accuracy": round(float(np.average(x @ weights > 0, weights=w)), 6),
    }


def partitions(seeds, folds=5):
    ordered = sorted(set(seeds), key=lambda s: digest(["split", s]))
    return {s: i % folds for i, s in enumerate(ordered)}


def improves_folds(control, trial):
    return trial["accuracy"] >= control["accuracy"] and all(
        a < b for a, b in zip(trial["fold_losses"], control["fold_losses"], strict=True)
    )


def compare_limits(rows, penalty):
    """Use the same five held-out fight groups, turns and penalty on both sides."""
    rows = [r for r in rows if r["pairs"]]
    fold = partitions(r["seed"] for r in rows)
    if len(fold) < 5:
        raise ValueError("Insufficient distinct training fights")
    x, w = matrix(rows, None, turns=True, limits=True)
    ids = np.array([fold[r["seed"]] for r in rows for _ in r["pairs"]])
    ending = np.array([r["ending"] for r in rows for _ in r["pairs"]], dtype=bool)
    if not ending.any() or ending.all():
        raise ValueError("Expected both starts and endings")
    result = {"fights": len(fold), "pairs": len(w), "penalty": penalty}
    for name, inputs in (("before", x[:, : -len(LIMITS)]), ("after", x)):
        scores = np.zeros(len(w))
        for i in range(5):
            train = ids != i
            weights, _ = solve_states(
                inputs[train], w[train], penalty, turns=True, limits=name == "after"
            )
            scores[~train] = inputs[~train] @ weights / 100
        loss = np.logaddexp(0, -scores)

        def average(mask, loss=loss):
            return round(float(np.average(loss[mask], weights=w[mask])), 5)

        result[name] = {
            "accuracy": round(float(np.average(scores > 0, weights=w)), 6),
            "loss": round(float(np.average(loss, weights=w)), 5),
            "fold_losses": [average(ids == i) for i in range(5)],
            "starts": average(~ending),
            "endings": average(ending),
        }
    return result


def preferred_penalty(options, penalty):
    control = next(row for row in options if row["penalty"] == penalty)
    better = [row for row in options if improves_folds(control, row)]
    return min(better, key=lambda row: (row["loss"], -row["accuracy"]), default=control)


def compare_penalties(
    rows, *, grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0), turns=False, supplement=None
):
    """Estimate pair loss on training fights withheld together across all their paths."""
    rows = [r for r in rows if r["pairs"]]
    folds = 5
    fold = partitions((r["seed"] for r in rows), folds)
    if len(fold) < folds:
        raise ValueError("Insufficient distinct training fights")
    if supplement is not None:
        extra, fraction = supplement
        if not 0 < fraction <= 1 or any(r["seed"] in fold for r in extra):
            raise ValueError("Supplement must use independent training fights and bounded weights")
        extra_x, extra_w = matrix(extra, None, turns=turns)
    totals = {penalty: np.zeros(3) for penalty in grid}
    losses = {penalty: [] for penalty in grid}
    for i in range(folds):
        train = [r for r in rows if fold[r["seed"]] != i]
        x, w = matrix([r for r in rows if fold[r["seed"]] == i], None, turns=turns)
        inputs, weights = matrix(train, None, turns=turns)
        if supplement is not None:
            # Evaluate only on real win/loss pairs. A longer loss is never a win.
            inputs = np.vstack((inputs, extra_x))
            weights = np.concatenate((weights, fraction * extra_w))
        for penalty in grid:
            fitted, _ = solve_states(inputs, weights, penalty, turns=turns)
            odds = x @ fitted / 100
            loss = w @ np.logaddexp(0, -odds)
            totals[penalty] += [w.sum(), loss, w @ (odds > 0)]
            losses[penalty].append(round(float(loss / w.sum()), 5))
    return {
        "folds": folds,
        "fights": len(fold),
        "pairs": sum(len(r["pairs"]) for r in rows),
        "choices": [
            {
                "penalty": penalty,
                "loss": round(float(loss / n), 5),
                "accuracy": round(float(correct / n), 6),
                "fold_losses": losses[penalty],
            }
            for penalty, (n, loss, correct) in totals.items()
        ],
    }


def compare_targets(starts, endings):
    """Compare held-out pair rankings within training. Keep an entire fight in one fold."""
    groups = {
        "starts": [r for r in starts if r["pairs"]],
        "endings": [r for r in endings if r["pairs"]],
    }
    seeds = {r["seed"] for group in groups.values() for r in group}
    folds = 5
    fold = partitions(seeds, folds)
    if any(len({fold[r["seed"]] for r in rows}) < folds for rows in groups.values()):
        return None
    results = {"folds": folds, "fights": len(fold)}
    totals = {k: np.zeros((2, 3)) for k in groups}
    for i in range(folds):
        train = {k: [r for r in rows if fold[r["seed"]] != i] for k, rows in groups.items()}
        pooled, _ = fit_states(train["starts"] + train["endings"], None, 1.0)
        for name, rows in groups.items():
            separate, _ = fit_states(train[name], None, 1.0)
            x, w = matrix([r for r in rows if fold[r["seed"]] == i], None)
            for j, weights in enumerate((pooled, separate)):
                odds = x @ weights / 100
                totals[name][j] += [w.sum(), w @ np.logaddexp(0, -odds), w @ (odds > 0)]
    for name, table in totals.items():
        results[name] = {
            key: {"loss": round(loss / n, 5), "accuracy": round(correct / n, 6)}
            for key, (n, loss, correct) in zip(("pooled", "separate"), table, strict=True)
        }
    return results
