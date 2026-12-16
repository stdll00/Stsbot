"""Extract the public representation for each choice in a recorded teacher run."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .backbone import Backbone
from .environment import Runs
from .imitate import replay_observations
from .teacher import prepare


def _init(root):
    global backbone, schema
    backbone = Backbone(root)
    schema = Runs(1, 0).schema


def _extract(job):
    source, output = job
    seed, obs, actions, logits = replay_observations(source, schema, [*backbone.net.tables, "mask"])
    globals_, options, scores, chosen, sizes, screens = [], [], [], [], [], []
    for i in np.flatnonzero(obs["mask"].sum(1) > 1):
        state = {k: v[i] for k, v in obs.items()}
        ids, context, moves = backbone(state)
        globals_.append(context)
        options.append(moves)
        scores.append(logits[i, ids])
        chosen.append(np.flatnonzero(ids == actions[i]).item())
        sizes.append(len(ids))
        screens.append(state["scalars"][schema.col("scalars", "decision_kind")])
    np.savez(
        output,
        seed=seed,
        context=np.stack(globals_),
        moves=np.concatenate(options),
        scores=np.concatenate(scores),
        chosen=chosen,
        sizes=sizes,
        screens=screens,
    )
    return source.name, len(sizes)


def extract(root, data, output, indices, workers):
    prepare(root)
    output.mkdir(exist_ok=True, parents=True)
    tasks = [(data / f"{i:06d}.npz", output / f"{i:06d}.npz") for i in indices]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(root,)) as pool:
        for name, rows in pool.map(_extract, tasks):
            print(name, rows, flush=True)
