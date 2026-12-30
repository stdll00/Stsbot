"""Recheck recorded single-action rescues with different hidden draws, on training only."""

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from scripts.verify_watcher_lines import replay
from stsbot.a20.heart_value import PRIOR, ValueModel, features

from . import battles, fit, teacher
from .files import Elapsed, digest, read

SAMPLES = 5


def forks(study, train, through):
    """Group alternatives to share the same resampled control at each decision."""
    from . import trials

    for i in range(through):
        folder = trials.directory(study, i)
        result = read(folder / "result.json")
        rows = read(folder / "teacher.jsonl.gz")
        if result["teacher"] != digest(rows):
            raise ValueError("Different training interventions")
        for row in rows:
            archived = row["method"] == "archived substitutions"
            if not archived and not (row.get("single") or {}).get("win"):
                continue
            source = train[row["seed"]]["source"]
            parent = None
            if not archived:
                previous = trials.directory(study, result["proposal"]["parent"])
                parent = read(previous / "model.json")
                if read(previous / "result.json")["model"] != digest(parent):
                    raise ValueError("Different continuation policy")
            loss = row["losses"][0]
            if row["public"]["moves"] != loss or row["public"]["stats"]["win"]:
                raise ValueError("Expected the original public loss")
            grouped = defaultdict(dict)
            for label in row["labels"]:
                if not archived and label["from"] != "recorded":
                    continue
                step = label["step"] - 1
                prior, alternative = label["actions"]
                single = row["wins"][label["from"]] if archived else row["single"]["moves"]
                if (
                    not 0 <= step < len(loss)
                    or loss[step] != prior
                    or prior == alternative
                    or single[: step + 1] != [*loss[:step], alternative]
                    or alternative in grouped[step]
                ):
                    raise ValueError("Expected a verified single action")
                grouped[step][alternative] = label
            if not grouped:
                raise ValueError("Missing intervention")
            for step, edits in sorted(grouped.items()):
                yield (
                    source,
                    parent,
                    {
                        "round": i,
                        "seed": source["seed"],
                        "prefix": loss[:step],
                        "prior": loss[step],
                        "alternatives": [edits[k] for k in sorted(edits)],
                    },
                )


def jobs(study, train, through):
    for source, model, fork in forks(study, train, through):
        # A world is shared by every choice at the same public prefix.
        for sample in range(SAMPLES):
            key = int(digest(["training-fork-v1", fork["seed"], fork["prefix"], sample])[:15], 16)
            yield source, model, fork, key


def world(source, fork, key):
    if source["seed"] != fork["seed"]:
        raise ValueError("Different training source")
    state, _ = battles.battles.entrance(source)
    state = teacher.branch(state, fork["prefix"], len(fork["prefix"]))
    before = state.observation()
    public = features(before, limits=True)
    mask = before["mask"].copy()
    state.determinize(key)
    after = state.observation()
    actions = [fork["prior"], *(label["actions"][1] for label in fork["alternatives"])]
    if (
        not np.array_equal(features(after, limits=True), public)
        or not np.array_equal(after["mask"], mask)
        or not mask[0, actions].all()
        or after["scalars"][0, 31]
    ):
        raise ValueError("Resampling changed a public training decision")
    return state, actions


def challenge(job):
    source, record, fork, key = job
    player = battles.battles
    started = perf_counter()
    state, actions = world(source, fork, key)
    model = ValueModel.load(record) if record else None
    paths = []
    for action in actions:
        after = state.copy()
        moves = [action]
        cost = {"calls": 0, "seconds": 0, "nodes": 0}
        if not after.step(action):
            continuation = player.play(after, model)
            moves.extend(continuation["moves"])
            cost = continuation["stats"]
        win, _ = replay(player.game, state, moves, "resampled training branch")
        paths.append({"moves": moves, "win": bool(win), "continuation": cost})
    return {
        "fork": fork,
        "key": key,
        "policy": digest(record),
        "paths": paths,
        "seconds": round(perf_counter() - started, 6),
    }


def verify_branch(state, action, path):
    moves, cost = path["moves"], path["continuation"]
    if (
        not moves
        or moves[0] != action
        or len(moves) != cost["calls"] + 1
        or cost["nodes"] < 0
        or cost["seconds"] < 0
    ):
        raise ValueError("Different resampled action or cost")
    game = battles.battles.game
    tail = state.copy()
    if tail.step(action):
        if len(moves) != 1 or cost["nodes"] or cost["seconds"]:
            raise ValueError("Unexpected terminal continuation")
        won, _ = replay(game, state, moves, "terminal rescue")
    else:
        won, _ = replay(game, tail, moves[1:], "resampled continuation", cost, check_overflow=True)
    if path["win"] is not bool(won):
        raise ValueError("Different resampled outcome")


def comparisons(job):
    """Reconstruct all branches, then label only a disagreement with the original move."""
    (source, model, fork, key), record = job
    if record["fork"] != fork or record["key"] != key or record["policy"] != digest(model):
        raise ValueError("Different resampled experiment")
    state, actions = world(source, fork, key)
    for action, path in zip(actions, record["paths"], strict=True):
        verify_branch(state, action, path)
    control, *alternatives = record["paths"]
    rows = []
    for other in alternatives:
        if control["win"] == other["win"]:
            continue
        # A previous rescue can become worse when the draw changes. Retain
        # both directions, including those favoring the originally losing hand.
        good, bad = (control, other) if control["win"] else (other, control)
        for ending in (False, True):
            _, pairs = teacher.labels(
                state, {"win": good["moves"]}, [bad["moves"]], endings=ending, limits=True
            )
            if pairs:
                row = {
                    "seed": source["seed"],
                    "ending": ending,
                    "margins": [delta[len(PRIOR) :].tolist() for _, delta in pairs],
                }
                rows.append(fit.encode((row, [(t, v[: len(PRIOR)]) for t, v in pairs])))
    return rows


def summarize(records):
    """A common control is charged once, even when it is compared with multiple edits."""
    results = defaultdict(Counter)
    keys = set()
    calls = nodes = count = 0
    inference = compute = 0.0
    for record in records:
        fork = record["fork"]
        identity = (fork["seed"], fork["round"], len(fork["prefix"]))
        if (*identity, record["key"]) in keys:
            raise ValueError("Repeated resampled world")
        keys.add((*identity, record["key"]))
        compute += record["seconds"]
        control, *others = record["paths"]
        for path in record["paths"]:
            count += 1
            cost = path["continuation"]
            calls += cost["calls"]
            nodes += cost["nodes"]
            inference += cost["seconds"]
        for label, other in zip(fork["alternatives"], others, strict=True):
            comparison = results[(*identity, label["actions"][1])]
            comparison[int(other["win"]) - int(control["win"])] += 1
    if not results or any(sum(c.values()) != SAMPLES for c in results.values()):
        raise ValueError("Incomplete intervention coverage")
    pooled = sum(results.values(), Counter())
    by_fight = defaultdict(list)
    for (seed, *_), values in results.items():
        by_fight[seed].append(values[1] - values[-1])
    return {
        "fights": len(by_fight),
        "forks": len({k[:-1] for k in keys}),
        "worlds": len(records),
        "edits": len(results),
        "paths": count,
        "gained": pooled[1],
        "lost": pooled[-1],
        "equal": pooled[0],
        "net_by_edit": dict(sorted(Counter(str(c[1] - c[-1]) for c in results.values()).items())),
        "fight_weighted_delta": round(
            float(np.mean([np.mean(values) / SAMPLES for values in by_fight.values()])), 6
        ),
        "calls": calls,
        "nodes": nodes,
        "inference_seconds": round(inference, 6),
        "worker_seconds": round(compute, 6),
    }


def compare_training(rows, extra, penalty, *, margins):
    """Only original, held-out fights are scored. All variants of a seed stay together."""
    rows = [r for r in rows if r["pairs"]]
    fold = fit.partitions(r["seed"] for r in rows)
    if len(fold) < 5 or any(row["seed"] not in fold for row in extra):
        raise ValueError("Unknown or insufficient training fights")

    def matrix(items):
        x, w = fit.matrix(items, None, turns=True, limits=margins)
        ids = np.array([fold[row["seed"]] for row in items for _ in row["pairs"]])
        return x, w, ids

    x, weights, ids = matrix(rows)
    result = {}
    for name, items in (("original", rows), ("augmented", [*rows, *extra])):
        inputs, w, groups = matrix(items)
        scores = np.empty(len(weights))
        for i in range(5):
            train = groups != i
            coeffs, _ = fit.solve_states(
                inputs[train], w[train], penalty, turns=True, limits=margins
            )
            scores[ids == i] = x[ids == i] @ coeffs / 100
        loss = np.logaddexp(0, -scores)
        result[name] = {
            "accuracy": round(float(np.average(scores > 0, weights=weights)), 6),
            "loss": round(float(np.average(loss, weights=weights)), 5),
            "fold_losses": [
                round(float(np.average(loss[ids == i], weights=weights[ids == i])), 5)
                for i in range(5)
            ],
        }
    result["improves"] = fit.improves_folds(result["original"], result["augmented"])
    return result


def collect(study, train, index, pool):
    """Bind resumable rollouts to all prior training interventions and their policies."""
    from . import trials

    root = trials.directory(study, index) / "resampling"
    tasks = list(jobs(study, train, index))
    binding = {"samples": SAMPLES, "jobs": digest(tasks)}
    trials.commit(root / "inputs.json", binding)
    elapsed = Elapsed(root / "time.json")
    if not elapsed.done:
        records = trials.cached(
            pool, challenge, tasks, root / "worlds", group=SAMPLES, timer=elapsed
        )
        trials.commit(root / "rollouts.jsonl.gz", records)
        elapsed.checkpoint(done=True)


def check(folder, report):
    root = folder / "resampling"
    for key, name in (
        ("inputs", "inputs.json"),
        ("rollouts", "rollouts.jsonl.gz"),
        ("labels", "labels.jsonl.gz"),
    ):
        if digest(read(root / name)) != report[key]:
            raise ValueError("Different saved resampling evidence")
    if read(root / "time.json") != {"done": True, "seconds": report["seconds"]}:
        raise ValueError("Inconsistent resampling time")


def assess(study, train, index, pool, rows, proposal, *, verify=False, reinfer=False):
    """Gate additional training on unseen original fights within the training split."""
    from . import trials

    root = trials.directory(study, index) / "resampling"
    tasks = list(jobs(study, train, index))
    binding = {"samples": SAMPLES, "jobs": digest(tasks)}
    if read(root / "inputs.json") != binding:
        raise ValueError("Resampling inputs changed")
    records = read(root / "rollouts.jsonl.gz")
    timing = read(root / "time.json")
    if not timing["done"] or timing["seconds"] < 0 or len(tasks) != len(records):
        raise ValueError("Incomplete resampling experiment")
    if reinfer:
        for actual, saved in zip(pool.map(challenge, tasks), records, strict=True):
            if [p["moves"] for p in actual["paths"]] != [p["moves"] for p in saved["paths"]]:
                raise ValueError("Different resampled continuation")
    checked = pool.map(comparisons, zip(tasks, records, strict=True))
    extra = [row for group in checked for row in group]
    path = root / "labels.jsonl.gz"
    if verify:
        if read(path) != extra:
            raise ValueError("Different labels for the resampled training decisions")
    else:
        trials.commit(path, extra)
    comparison = compare_training(
        rows, extra, proposal["penalty"], margins=bool(proposal.get("limits"))
    )
    report = {
        "inputs": digest(binding),
        "rollouts": digest(records),
        "seconds": timing["seconds"],
        **summarize(records),
        "extra_pairs": sum(len(r["pairs"]) for r in extra),
        "extra_fights": len({r["seed"] for r in extra}),
        "labels": digest(extra),
        "comparison": comparison,
    }
    return ([*rows, *extra] if comparison["improves"] else rows), report


def inherit(study, index, rows):
    """An accepted augmentation remains available to descendants of that model."""
    from . import trials

    folder = trials.directory(study, index)
    report = read(folder / "result.json")["resampling"]
    extra = read(folder / "resampling/labels.jsonl.gz")
    if not report["comparison"]["improves"] or digest(extra) != report["labels"]:
        raise ValueError("Cannot inherit rejected or changed resampling labels")
    return [*rows, *extra]
