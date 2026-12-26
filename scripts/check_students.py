"""Check the published numpy policies against Torch over real A20H decisions."""

import gzip
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import torch

from scripts.model_versions import (
    boss_release,
    check_versions,
    combined_release,
    deck_release,
    double_release,
    power_release,
    search_release,
    stance_release,
    supply_release,
    v17_model,
)
from scripts.play_browser import NativeSearch
from stsbot.a20.environment import Runs
from stsbot.a20.keys import KeyGuard
from stsbot.a20.refinement import RichEncoder
from stsbot.a20.student import Student


def check_search(out, meta, release, load_policy):
    """Drive the exported search on a frozen boss decision with the native simulator."""
    params = release["search"]
    for name, config in (
        ("late", params),
        ("act3", params["act3"]),
        ("silent-city", params["city"]),
    ):
        if hashlib.sha256((out / (name + ".npz")).read_bytes()).hexdigest() != config["sha256"]:
            raise ValueError(f"Wrong published {name} model")
    example = json.loads(Path("experiments/browser-v1.4/example.json").read_text(encoding="utf8"))
    game = Runs(1, 2026, [int(example["seed"])], character="silent")
    for action in example["prefix"]:
        assert not game.step([action])["terminated"][0]
    obs = {k: v[0] for k, v in game.observe().items()}
    assert obs["scalars"][game.schema.col("scalars", "floor")] == 50
    bridge = NativeSearch(game, record=True)

    old = load_policy(meta, "silent", out, previous=True)(obs)
    assert "search" not in old
    assert np.flatnonzero(obs["mask"])[np.argmax(old["scores"])] == example["prior"]
    predict = load_policy(meta, "silent", out, previous=True, search=params, advance=bridge.advance)
    result = bridge.predict(predict, obs)
    steps = bridge.steps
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
    bridge = NativeSearch(game, record=True)
    # The archived Heart win used v1.6's original 50% gate.
    manifest = check_versions()
    v16 = manifest["archive"]["silent"][0]["search"]
    assisted = manifest["models"]["silent"]["search"]
    assert hashlib.sha256((out / "silent-value.npz").read_bytes()).hexdigest() == assisted["sha256"]
    live = load_policy(meta, "silent", out, search=assisted, advance=bridge.advance)
    live_steps = []
    predict = load_policy(meta, "silent", out, previous=True, search=v16, advance=bridge.advance)
    floor = game.schema.col("scalars", "floor")
    verified = set()
    expected = trace["prefix"] + trace["planned"]
    for i, action in enumerate(expected):
        obs = {k: v[0] for k, v in game.observe().items()}
        stage = int(obs["scalars"][floor])
        if stage in (33, 50, 51, 55, 56) and stage not in verified:
            result = bridge.predict(predict, obs)
            steps = bridge.steps
            if stage == 33:
                assert result["search"] == {"encounter": {"floor": 33, "active": False}}
                assert not steps
            elif stage < 55:
                assert result["search"] == {"pair": False}
            else:
                assert result["search"]["action"] == action
                assert bool(result.get("heart")) == (stage == 56)
                assert steps
            current = bridge.predict(live, obs)
            if stage == 33:
                assert "search" not in current and not bridge.steps
            else:
                search = current["search"]
                assert "heart" not in current and bridge.steps
                assert (search["trials"], search["turns"]) == (4, 2)
                assert obs["mask"][search["action"]]
                live_steps.append(
                    {
                        "seed": "14503501355134772913",
                        "prefix": expected[:i],
                        "chosen": search["action"],
                        "steps": bridge.steps,
                    }
                )
            verified.add(stage)
        assert bool(game.step([action])["terminated"][0]) == (i == len(expected) - 1)
    assert verified == {33, 50, 51, 55, 56}
    assert game.result(0)["heart_killed"] and game.result(0)["hp"] == 17

    # Exercise the exported deck features and two-turn planner on actual divergences.
    examples = {
        59: (10391307412750514603, "CARD_REWARD"),
        184: (12617799695993381502, "CAMPFIRE"),
        37268: (9976855668059727242, "COMBAT_TURN"),
    }
    with gzip.open("experiments/browser-v1.5/holdout.jsonl.gz", "rt") as f:
        cases = {t["index"]: t for t in map(json.loads, f) if t["index"] in examples}
    late_only = {k: v for k, v in params.items() if k not in ("act3", "city")}
    for index, (seed, kind) in examples.items():
        trace = cases[index]
        offset = next(i for i, (a, b) in enumerate(zip(trace["prior"], trace["planned"])) if a != b)
        game = Runs(1, 2026, [seed], character="silent")
        bridge = NativeSearch(game, record=True)
        current = load_policy(
            meta, "silent", out, previous=True, search=params, advance=bridge.advance
        )
        previous = load_policy(
            meta, "silent", out, previous=True, search=late_only, advance=bridge.advance
        )
        for action in trace["prefix"] + trace["prior"][:offset]:
            assert not game.step([action])["terminated"][0]
        obs = {k: v[0] for k, v in game.observe().items()}
        assert obs["scalars"][game.schema.col("scalars", "decision_kind")] == game.schema.code(
            "decision_kind", kind
        )
        old = bridge.predict(previous, obs)
        new = bridge.predict(current, obs)
        steps = bridge.steps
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
    with gzip.open("experiments/browser-v1.6/selection.jsonl.gz", "rt") as f:
        trace = next(t for t in map(json.loads, f) if t["index"] == 19851)
    game = Runs(1, 2026, [17581108320874744813], character="silent")
    bridge = NativeSearch(game, record=True)
    for action in trace["prefix"]:
        assert not game.step([action])["terminated"][0]
    obs = {k: v[0] for k, v in game.observe().items()}
    assert obs["scalars"][floor] == 33
    previous = {k: v for k, v in params.items() if k != "city"}
    baseline = load_policy(
        meta, "silent", out, previous=True, search=previous, advance=bridge.advance
    )
    current = load_policy(meta, "silent", out, previous=True, search=params, advance=bridge.advance)
    old = bridge.predict(baseline, obs)
    new = bridge.predict(current, obs)
    steps = bridge.steps
    assert old["city"] and new["city"] and "search" not in old
    assert np.flatnonzero(obs["mask"])[np.argmax(old["scores"])] == trace["prior"][0] == 71
    decision = new["search"]
    assert decision["encounter"] == {"floor": 33, "active": True}
    assert decision["changed"] and decision["turns"] == decision["trials"] == 2
    assert decision["action"] == trace["city"][0] == 43 and len(steps) > 1
    print("Act II boss search verified", len(steps), "steps")
    return [
        {
            "seed": str(example["seed"]),
            "prefix": example["prefix"],
            "chosen": example["chosen"],
            "steps": example_steps,
        },
        *live_steps,
        {"seed": "17581108320874744813", "prefix": trace["prefix"], "chosen": 43, "steps": steps},
    ]


def sample_cases(releases):
    for index, hero in enumerate(("ironclad", "silent", "defect", "watcher")):
        live = releases["models"][hero]
        yield index, hero, live, live["examples"][0]
        for key, variant in (
            ("doubleBoss", double_release),
            ("combinedTrial", combined_release),
            ("searchTrial", search_release),
            ("supplyTrial", supply_release),
            ("deckTrial", deck_release),
            ("bossTrial", boss_release),
            ("powerTrial", power_release),
            ("stanceTrial", stance_release),
        ):
            for example in releases[key].get(hero, {}).get("examples", []):
                yield index, hero, variant(releases, hero), example


def check_samples(out, meta, releases, module):
    """Run the first changed decision through the exported policy and record its lookahead."""
    samples = []
    for index, hero, release, example in sample_cases(releases):
        folder = Path("experiments") / ("browser-" + release["version"])
        with gzip.open(folder / f"match-{example['seed']}.json.gz") as f:
            old, current = json.load(f)
        assert old["seed"] == current["seed"]
        assert current["version"] == release["version"]
        assert old["version"] == example["from"]
        cut = next(
            i
            for i, (a, b) in enumerate(zip(old["frames"], current["frames"]))
            if a["chosen"] != b["chosen"]
        )
        prefix = [f["chosen"] for f in old["frames"][:cut]]
        game = Runs(1, 2026, [int(old["seed"])], character=hero)
        for move in prefix:
            assert not game.step([move])["terminated"][0]
        bridge = NativeSearch(game, record=True)
        obs = {k: v[0] for k, v in game.observe().items()}
        prior = old["frames"][cut]["chosen"]
        chosen = current["frames"][cut]["chosen"]
        if hero == "ironclad":
            protect = module["make_protection"](module["setup_schema"](meta), bridge.advance)
            reasons, allowed = bridge.predict(protect, obs)
            assert reasons[prior] == "smoke" and allowed[chosen] and not allowed[prior]
        elif release["search"].get("assist"):
            predict = module["load_policy"](
                meta, hero, out, search=release["search"], advance=bridge.advance
            )
            result = bridge.predict(predict, obs)
            assert result["guide"] == chosen
            assert result["silentAssist"] == current["frames"][cut]["silentAssist"] == "shop/Pain"
        elif release["search"].get("deckPower"):
            predict = module["load_policy"](
                meta,
                hero,
                out,
                previous=hero == "silent",
                search=release["search"],
                advance=bridge.advance,
            )
            decision = bridge.predict(predict, obs)["search"]
            assert decision["prior"] == prior and decision["action"] == chosen
            rule = "stancePlan" if "stancePlan" in release["search"] else "deckPower"
            assert decision[rule] == current["frames"][cut]["search"][rule]
        elif "double" in release["search"]:
            config = release["search"]
            path = out / (
                hero + ("-double-168.npz" if release["version"] == "v1.13" else "-double.npz")
            )
            assert hashlib.sha256(path.read_bytes()).hexdigest() == config["double"]["sha256"]
            predict = module["load_policy"](meta, hero, out, search=config, advance=bridge.advance)
            decision = bridge.predict(predict, obs)["search"]
            if release["version"] in ("v1.11", "v1.12", "v1.13"):
                stage = current["frames"][cut]["floor"]
                reference_release = {
                    "v1.10": search_release,
                    "v1.11": supply_release,
                    "v1.12": deck_release,
                }
                before = reference_release[example["from"]](releases, hero)
                reference = NativeSearch(game)
                compare = module["load_policy"](
                    meta, hero, out, search=before["search"], advance=reference.advance
                )
                output = reference.predict(compare, obs)
                original = output.get("search", {}).get("action")
                if original is None:
                    original = np.flatnonzero(obs["mask"])[np.argmax(output["scores"])]
                assert original == prior
                if release["version"] == "v1.13":
                    assert stage in (50, 51)
                    budget = config["double"]
                else:
                    assert 53 <= stage <= 55
                    if stage < 55:
                        assert decision["supplies"]
                    else:
                        assert decision.get("reserve", False) == (release["version"] == "v1.11")
                    budget = config["supplies" if stage < 55 else "final"]
            else:
                budget = config.get("heart", config.get("final", config["double"]))
            assert decision["action"] == chosen and bridge.steps
            assert all(decision[k] == budget[k] for k in ("turns", "trials"))
        else:
            load = module["load_policy"]
            config = release["search"]
            if hero != "silent":
                p = out / (hero + "-city.npz")
                assert hashlib.sha256(p.read_bytes()).hexdigest() == config["city"]["sha256"]
            # Resume inside the fight using the gate evaluated at its entrance.
            entry = current["frames"][cut]["search"]["encounter"]
            assert entry == {"floor": 33, "active": True}
            predict = load(
                meta,
                hero,
                out,
                previous=hero == "silent",
                search=dict(config, encounter=entry),
                advance=bridge.advance,
            )
            result = bridge.predict(predict, obs)
            assert result["city"] and result["search"]["action"] == chosen
            assert bridge.steps
            if release["version"] == "v1.10":
                assert all(result["search"][k] == config["city"][k] for k in ("turns", "trials"))
                reference = NativeSearch(game)
                old_config = dict(v17_model(releases, hero)["search"], encounter=entry)
                old_predict = load(
                    meta,
                    hero,
                    out,
                    previous=hero == "silent",
                    search=old_config,
                    advance=reference.advance,
                )
                assert reference.predict(old_predict, obs)["search"]["action"] == prior
            else:
                assert result["search"]["changed"]
                assert np.flatnonzero(obs["mask"])[np.argmax(result["scores"])] == prior
        samples.append(
            {
                "hero": index,
                "seed": old["seed"],
                "prefix": prefix,
                "chosen": chosen,
                "steps": bridge.steps,
            }
        )

    # Verify an immediate loss check separately from the key opportunity.
    with gzip.open("experiments/five_hour/ironclad-previous.jsonl.gz", "rt") as stream:
        case = next(row for row in map(json.loads, stream) if row["index"] == 12162)
    game = Runs(1, 2026, [case["game_seed"]], character="ironclad")
    prefix = case["actions"][:1128]
    for move in prefix:
        assert not game.step([move])["terminated"][0]
    bridge = NativeSearch(game, record=True)
    obs = {k: v[0] for k, v in game.observe().items()}
    protect = module["make_protection"](module["setup_schema"](meta), bridge.advance)
    reasons, allowed = bridge.predict(protect, obs)
    assert reasons[0] == "lethal" and not allowed[0] and allowed[51]
    assert len(bridge.steps) == 1
    samples.append(
        {
            "hero": 0,
            "seed": str(case["game_seed"]),
            "prefix": prefix,
            "chosen": 51,
            "steps": bridge.steps,
        }
    )
    print("Verified", len(samples), "published and trial decisions, including the Ironclad rescue")
    return samples


@torch.no_grad()
def check(out, seeds=None):
    releases = check_versions()
    meta = json.loads((out / "encoder.json").read_text(encoding="utf8"))
    module = runpy.run_path(str(out / "policy.py"))
    load_policy = module["load_policy"]
    for hero in releases["archive"]:
        for previous in (True, False):
            path = out / (hero + ("-previous.npz" if previous else ".npz"))
            release = releases["archive"][hero][-1] if previous else releases["models"][hero]
            if hashlib.sha256(path.read_bytes()).hexdigest() != release["sha256"]:
                raise ValueError(f"Wrong published weights for {hero}")
            game = Runs(1, 2026, [(seeds or {}).get(hero, 1)], character=hero)
            model = Student.load(path, hero)
            predict = load_policy(meta, hero, out, previous=previous)
            verify_run(game, model, predict, previous)
    return check_search(out, meta, releases["previous"]["silent"], load_policy) + check_samples(
        out, meta, releases, module
    )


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
