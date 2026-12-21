"""Check the published numpy policies against Torch over real A20H decisions."""

import gzip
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


def check_search(out, meta, release, load_policy):
    """Drive the exported search on a frozen boss decision with the native simulator."""
    params = release["search"]
    if hashlib.sha256((out / "late.npz").read_bytes()).hexdigest() != params["sha256"]:
        raise ValueError("Wrong published turn value model")
    if hashlib.sha256((out / "act3.npz").read_bytes()).hexdigest() != params["act3"]["sha256"]:
        raise ValueError("Wrong published Act III model")
    example = json.loads(Path("experiments/browser-v1.4/example.json").read_text(encoding="utf8"))
    game = Runs(1, 2026, [int(example["seed"])], character="silent")
    for action in example["prefix"]:
        assert not game.step([action])["terminated"][0]
    obs = {k: v[0] for k, v in game.observe().items()}
    assert obs["scalars"][game.schema.col("scalars", "floor")] == 50
    env = game.env
    branches = None
    steps = []

    def advance(request):
        nonlocal branches
        indices, actions, seeds = request.T.astype(np.int64)
        block = env.alloc_pool_block(len(indices))
        if branches is None:
            assert (seeds >= 0).all()
            roots, failed = env.pool_roots(np.zeros_like(indices), seeds, strict=False)
            assert not len(failed)
            branches = env.pool_expand(roots, actions, block)
        else:
            assert (seeds == -1).all()
            env.pool_step(branches[indices], actions, block)
        assert not block["error_code"].any() and not block["truncated"].any()
        raw = b"".join(
            block[k].tobytes() for k in (*game.schema.obs_tables, "events", "terminated")
        )
        steps.append({"request": request.tolist(), "sha256": hashlib.sha256(raw).hexdigest()})
        return raw

    old = load_policy(meta, "silent", out, previous=True)(obs)
    assert "search" not in old
    assert np.flatnonzero(obs["mask"])[np.argmax(old["scores"])] == example["prior"]
    predict = load_policy(meta, "silent", out, search=params, advance=advance)
    try:
        result = predict(obs)
    finally:
        env.pool_clear()
    np.testing.assert_array_equal(old["scores"], result["scores"])
    assert result["search"]["action"] == example["chosen"]
    assert result["search"]["changed"] and len(steps) > 1
    print(
        "Silent lookahead verified", example["prior"], "->", example["chosen"], len(steps), "steps"
    )
    example_steps = steps
    # Also cover the other branch of the entrance decision and the Heart head.
    with gzip.open("experiments/browser-v1.4/review.jsonl.gz", "rt") as f:
        trace = next(t for t in map(json.loads, f) if t["index"] == 32756)
    game = Runs(1, 2026, [14503501355134772913], character="silent")
    env = game.env
    predict = load_policy(meta, "silent", out, search=params, advance=advance)
    floor = game.schema.col("scalars", "floor")
    verified = set()
    expected = trace["prefix"] + trace["planned"]
    for i, action in enumerate(expected):
        obs = {k: v[0] for k, v in game.observe().items()}
        stage = int(obs["scalars"][floor])
        if stage in (50, 51, 55, 56) and stage not in verified:
            branches = None
            steps = []
            try:
                result = predict(obs)
            finally:
                env.pool_clear()
            if stage < 55:
                assert result["search"] == {"pair": False}
            else:
                assert result["search"]["action"] == action
                assert bool(result.get("heart")) == (stage == 56)
                assert steps
            verified.add(stage)
        assert bool(game.step([action])["terminated"][0]) == (i == len(expected) - 1)
    assert verified == {50, 51, 55, 56}
    assert game.result(0)["heart_killed"] and game.result(0)["hp"] == 17

    # Exercise the exported deck features and two-turn planner on actual divergences.
    examples = {
        59: (10391307412750514603, "CARD_REWARD"),
        184: (12617799695993381502, "CAMPFIRE"),
        37268: (9976855668059727242, "COMBAT_TURN"),
    }
    with gzip.open("experiments/browser-v1.5/holdout.jsonl.gz", "rt") as f:
        cases = {t["index"]: t for t in map(json.loads, f) if t["index"] in examples}
    late_only = {k: v for k, v in params.items() if k != "act3"}
    for index, (seed, kind) in examples.items():
        trace = cases[index]
        offset = next(i for i, (a, b) in enumerate(zip(trace["prior"], trace["planned"])) if a != b)
        game = Runs(1, 2026, [seed], character="silent")
        env = game.env
        current = load_policy(meta, "silent", out, search=params, advance=advance)
        previous = load_policy(
            meta, "silent", out, previous=True, search=late_only, advance=advance
        )
        for action in trace["prefix"] + trace["prior"][:offset]:
            assert not game.step([action])["terminated"][0]
        obs = {k: v[0] for k, v in game.observe().items()}
        assert obs["scalars"][game.schema.col("scalars", "decision_kind")] == game.schema.code(
            "decision_kind", kind
        )
        branches = None
        steps = []
        try:
            old = previous(obs)
            new = current(obs)
        finally:
            env.pool_clear()
        assert "search" not in old and "deckGuide" not in old
        assert (
            old.get("guide", np.flatnonzero(obs["mask"])[np.argmax(old["scores"])])
            == trace["prior"][offset]
        )
        if kind == "COMBAT_TURN":
            decision = new["search"]
            assert decision["encounter"] == {"floor": 40, "active": True}
            assert decision["changed"] and decision["turns"] == decision["trials"] == 2
            assert decision["action"] == trace["planned"][offset] and len(steps) > 1
        else:
            assert new["deckGuide"] and new["guide"] == trace["planned"][offset]
    print("Act III reward, rest and elite decisions verified")
    return example_steps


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
    return check_search(out, meta, releases["models"]["silent"], load_policy)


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
    steps = check(Path("runs/advisor-site"))
    Path("runs/expected-search.json").write_text(json.dumps(steps), encoding="utf8")
