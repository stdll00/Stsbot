"""Check the published numpy policies against Torch over real A20H decisions."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import torch

from scripts.model_versions import check_versions
from stsbot.a20.environment import Runs
from stsbot.a20.student import Student


@torch.no_grad()
def check(out):
    published = check_versions()["models"]
    meta = json.loads((out / "encoder.json").read_text(encoding="utf8"))
    load_policy = runpy.run_path(str(out / "policy.py"))["load_policy"]
    for hero in ("silent", "defect", "watcher"):
        path = out / f"{hero}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != published[hero]["sha256"]:
            raise ValueError(f"Wrong published weights for {hero}")
        game = Runs(1, 2026, [1], character=hero)
        model = Student.load(path, hero)
        encode = model.encoder(game.schema)
        scores = load_policy(meta, hero, out)
        for step in range(3000):
            obs = game.observe()
            choices = encode(obs)
            expected = model(choices)[0].numpy()[0]
            actual = scores({k: v[0] for k, v in obs.items()})
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
            # Identical card copies can trade places on a floating-point tie.
            a, b = np.argmax(actual), np.argmax(expected)
            if a != b:
                for features in (choices.moves, choices.ids):
                    torch.testing.assert_close(features[0, a], features[0, b], rtol=0, atol=0)
            action = choices.engine_actions(torch.tensor([np.argmax(actual)]))
            if game.step(action)["terminated"][0]:
                print(hero, step + 1, "decisions verified", game.result(0)["outcome"])
                break
        else:
            raise AssertionError("No terminal result")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check(Path("runs/advisor-site"))
