# Appended to the shared student encoder by seed_pages.bundle_students.
# Each call has one state, and all choices are legal (no batch padding).
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "Encoder" not in globals():
    from stsbot.a20.student import TABLES, Encoder


def load_policy(meta, hero, directory="."):
    global vocab_names

    def vocab_names():
        return {name: values[1:] for name, values in meta["v"].items()}

    class Schema:
        enums = meta["enums"]

        def code(self, table, name):
            return self.enums[table].index(name)

        def __getitem__(self, table):
            fields = meta["columns"][table]
            return SimpleNamespace(
                columns=[SimpleNamespace(name=k, offset=i) for i, k in enumerate(fields)]
            )

    with np.load(Path(directory) / (hero + ".npz")) as data:
        if str(data["character"]) != hero or "refine_states" in data:
            raise ValueError("Unexpected policy")
        encoder = Encoder(Schema(), hero, tactical=bool(data.get("tactical", False)))
        params = dict(data)

    def linear(x, key):
        return x @ params[key + ".weight"].T + params[key + ".bias"]

    def silu(x):
        return x / (1 + np.exp(-x))

    def scores(obs):
        state, moves, ids, _ = encoder({k: obs[k][None] for k in TABLES})
        embedded = params["embedding.weight"][ids[0]].reshape(len(ids[0]), -1)
        inputs = np.concatenate((moves[0], embedded), axis=1)
        choices = linear(silu(linear(inputs, "move.0")), "move.2")
        combined = np.concatenate((state[0], choices.mean(axis=0)))
        context = linear(silu(linear(combined, "context.0")), "context.2")
        hidden = linear(silu(choices + context), "policy.1")
        return linear(silu(hidden), "policy.3").ravel().tolist()

    return scores
