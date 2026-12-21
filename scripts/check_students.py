"""Check the published numpy policies against Torch over real A20H decisions."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import torch

from scripts.model_versions import check_versions
from stsbot.a20.environment import Runs
from stsbot.a20.keys import KeyGuard
from stsbot.a20.refinement import RichEncoder
from stsbot.a20.student import Student


@torch.no_grad()
def check(out, seeds=None):
    releases = check_versions()
    meta = json.loads((out / "encoder.json").read_text(encoding="utf8"))
    load_policy = runpy.run_path(str(out / "policy.py"))["load_policy"]
    for hero in releases["previous"]:
        for previous in (True, False):
            path = out / (hero + ("-previous.npz" if previous else ".npz"))
            release = releases["previous" if previous else "models"][hero]
            if hashlib.sha256(path.read_bytes()).hexdigest() != release["sha256"]:
                raise ValueError(f"Wrong published weights for {hero}")
            game = Runs(1, 2026, [(seeds or {}).get(hero, 1)], character=hero)
            model = Student.load(path, hero)
            predict = load_policy(meta, hero, out, previous=previous)
            verify_run(game, model, predict, previous)


def verify_run(game, model, predict, previous):
    encode = model.encoder(game.schema)
    # The browser keeps all logits and lets the user override the guide.
    raw = RichEncoder(game.schema, model.character, model.tactical) if model.guide else encode
    guard = KeyGuard(game.schema)
    corrections = guided = boss = 0
    for step in range(3000):
        obs = game.observe()
        row = {k: v[0] for k, v in obs.items()}
        choices = raw(obs)
        expected = model(choices)[0].numpy()[0]
        prediction = predict(row)
        actual = prediction["scores"]
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
        # Identical card copies can trade places on a floating-point tie.
        a, b = np.argmax(actual), np.argmax(expected)
        if a != b:
            for features in (choices.moves, choices.ids):
                torch.testing.assert_close(features[0, a], features[0, b], rtol=0, atol=0)
        action = int(choices.actions[0, a])
        if model.guide:
            offered = encode(obs)
            if "guide" in prediction:
                assert offered.actions.tolist() == [[prediction["guide"]]]
                action = prediction["guide"]
                guided += 1
            else:
                torch.testing.assert_close(offered.actions, choices.actions)
        else:
            assert "guide" not in prediction
        city = model.city is not None and round(float(choices.state[0, 1]) * 57) == 33
        active = city and float(choices.state[0, 6]) > 0
        assert bool(prediction.get("city")) == active
        boss += int(active)
        change = guard.restrict(row, action) if model.endgame is not None else None
        if change:
            reason, mask = change
            allowed = encode(dict(obs, mask=mask[None]))
            action = int(allowed.engine_actions(model(allowed)[0].argmax(1))[0])
            assert prediction["keyGuard"] == {"reason": reason, "action": action}
            corrections += 1
        else:
            assert "keyGuard" not in prediction
        if game.step([action])["terminated"][0]:
            stats = game.result(0)
            print(
                model.character,
                "previous" if previous else "current",
                step + 1,
                "decisions verified",
                stats["floor"],
                "floor",
                corrections,
                "key assists",
                guided,
                "guide choices",
                boss,
                "Act 2 boss decisions",
            )
            return
    raise AssertionError("No terminal result")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check(Path("runs/advisor-site"))
