"""Check live Heart decisions on development positions with resampled hidden state."""

from math import isfinite
from time import perf_counter

import numpy as np
import torch

from stsbot.a20.heart_value import HeartPlayer, ValueModel, features
from stsbot.a20.review import restore, snapshot

from . import battles, cohorts, teacher
from .files import digest, read, write

SHUFFLES = (41, 89, 271)
LIMIT = 8


def positions(cases, pairs):
    """Use the first disagreement with the reference, independent of either outcome."""
    probes = []
    for source, pair in zip(cases, pairs, strict=True):
        if (source["seed"], source["index"]) != (pair["seed"], pair["index"]):
            raise ValueError("Different development source in public check")
        left, right = (arm["moves"] for arm in pair["arms"])
        if not left or not right:
            raise ValueError("Missing live Heart decisions")
        step = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
        if step is None and len(left) != len(right):
            raise ValueError("Different endings after identical actions")
        # Prioritize changed moves. If the policies agree everywhere, still
        # exercise the real player at the entrance, including its fallback.
        probes.append(
            (step is None, digest(["public-check", source["seed"]]), source, right, step or 0)
        )
    if not probes:
        raise ValueError("No development positions to check")
    probes.sort(key=lambda p: p[:2])
    return [(case, moves, index) for _, _, case, moves, index in probes[:LIMIT]]


@torch.inference_mode()
def probe(player, model, source, moves, index):
    """Only the evaluator sees the original trajectory and the hidden resampling keys."""
    entry, _ = player.entrance(source)
    before = teacher.branch(entry, moves, index)
    obs = before.observation()
    limits = model.for_turn(int(obs["scalars"][0, 9])).limit_weights is not None
    visible = features(obs, limits=limits)
    nodes = calls = fallbacks = 0
    for shuffle in (None, *SHUFFLES):
        state = before.copy()
        if shuffle is not None:
            state.determinize(shuffle)
        current = state.observation()
        if not np.array_equal(features(current, limits=limits), visible) or not np.array_equal(
            current["mask"], obs["mask"]
        ):
            raise ValueError(
                "Public features or legal actions changed when resampling hidden state"
            )
        game = player.game
        restore(game, state)
        policy = HeartPlayer(game, player.base, model)
        view = snapshot(game)
        screen = int(view["scalars"][player.s["decision_kind"]])
        action = policy(view, screen)
        if action != moves[index] or not view["mask"][action] or game.env.pool_live:
            raise ValueError("Live decision changed when replaying a public position")
        nodes += policy.nodes
        fallbacks += policy.fallback
        calls += 1
    return {
        "seed": source["seed"],
        "step": index + 1,
        "action": moves[index],
        "calls": calls,
        "fallbacks": fallbacks,
        "nodes": nodes,
    }


def assess(sample, frozen):
    model = ValueModel.load(frozen["models"][1])
    player = battles.Battles(model.character)
    start = perf_counter()
    results = [probe(player, model, *args) for args in sample]
    return {
        "selection": digest(frozen),
        "shuffles": list(SHUFFLES),
        "positions": results,
        "seconds": round(perf_counter() - start, 6),
    }


def verify(root, folder, dev, frozen, *, reinfer=False):
    report = read(folder / "public-check.json")
    if report["selection"] != digest(frozen) or report["shuffles"] != list(SHUFFLES):
        raise ValueError("Different public check binding")
    if not isfinite(report["seconds"]) or report["seconds"] < 0:
        raise ValueError("Invalid public check duration")
    sample = positions(*cohorts.development_cases(root, frozen["candidate"], dev))
    for row, (case, moves, index) in zip(report["positions"], sample, strict=True):
        if (
            row["seed"] != case["seed"]
            or row["step"] != index + 1
            or row["action"] != moves[index]
            or row["calls"] != 1 + len(SHUFFLES)
            or type(row["nodes"]) is not int
            or row["nodes"] < 0
            or type(row["fallbacks"]) is not int
            or not 0 <= row["fallbacks"] <= row["calls"]
        ):
            raise ValueError("Different public check position or cost")
    if reinfer and assess(sample, frozen)["positions"] != report["positions"]:
        raise ValueError("Different live decisions or search costs")
    return report


def ensure(root, folder, dev, frozen):
    """Fail closed before opening a panel. Resume a completed check after a freeze."""
    path = folder / "public-check.json"
    if path.is_file():
        return verify(root, folder, dev, frozen)
    sample = positions(*cohorts.development_cases(root, frozen["candidate"], dev))
    result = assess(sample, frozen)
    write(path, result)
    return result
