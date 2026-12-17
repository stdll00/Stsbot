"""Extract the public representation for each choice in a recorded teacher run."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .backbone import Backbone
from .characters import DEFAULT
from .environment import Runs
from .imitate import replay_observations
from .teacher import prepare


def _init(root, character):
    global backbone, schema
    backbone = Backbone(root, character)
    schema = Runs(1, 0, character=character).schema


def _extract(job):
    source, output, character = job
    seed, obs, actions, logits = replay_observations(
        source, schema, [*backbone.net.tables, "mask"], character
    )
    rows = []
    screen = schema.col("scalars", "decision_kind")
    for i in np.flatnonzero(obs["mask"].sum(1) > 1):
        state = {k: v[i] for k, v in obs.items()}
        rows.append((*backbone(state), state["scalars"][screen], logits[i], actions[i]))
    np.savez(output, seed=seed, character=character, **pack_choices(rows))
    return source.name, len(rows)


def pack_choices(rows):
    ids, context, moves, screens, logits, actions = zip(*rows, strict=True)
    return {
        "context": np.stack(context),
        "moves": np.concatenate(moves),
        "scores": np.concatenate([z[i] for z, i in zip(logits, ids, strict=True)]),
        "chosen": [np.flatnonzero(i == a).item() for i, a in zip(ids, actions, strict=True)],
        "sizes": [len(i) for i in ids],
        "screens": screens,
    }


def extract(root, data, output, indices, workers, character=DEFAULT):
    prepare(root, character)
    output.mkdir(exist_ok=True, parents=True)
    tasks = [(data / f"{i:06d}.npz", output / f"{i:06d}.npz", character) for i in indices]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(root, character)
    ) as pool:
        for name, rows in pool.map(_extract, tasks):
            print(name, rows, flush=True)
