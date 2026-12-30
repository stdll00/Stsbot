"""Public-only Heart planning and the retained A20H replay evidence."""

import gzip
import json

import numpy as np
import pytest

from scripts.ascension_replay import replay
from scripts.eval_silent_heart import DATA, comparison, entries, summary
from scripts.silent_copilot import current
from scripts.silent_forecast import Run
from stsbot.a20.environment import Runs
from stsbot.a20.review import restore
from stsbot.a20.silent_heart import SilentHeart, keep_actor


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


@pytest.mark.parametrize("index,dome", [(3938, False), (3023, True)])
def test_decision_uses_only_public_information(index, dome, monkeypatch):
    row = next(
        r for r in read(DATA / "heart.jsonl.gz") if r["cohort"] == "dev" and r["index"] == index
    )
    start = row["start"]
    entry = Run(index, int(row["game_seed"]), row["actions"][:start]).snapshot()
    game = Runs(1, 2026, character="silent")
    planner = SilentHeart(game)
    roots, samples = game.env.pool_roots, []

    def public(slots, seeds, **options):
        assert seeds is not None
        samples.append(list(seeds))
        return roots(slots, seeds, **options)

    monkeypatch.setattr(game.env, "pool_roots", public)
    decisions = []
    for shuffle in (41, 89):
        other = entry.copy()
        other.determinize(shuffle)
        restore(game, other)
        obs = {k: v.copy() for k, v in current(game).items()}
        assert bool(obs["scalars"][planner.s["runic_dome"]]) == dome
        prior = int(np.flatnonzero(obs["mask"])[0])
        plan = planner.plan(obs, prior)
        assert plan is not None and obs["mask"][plan["pick"]]
        assert not game.env.pool_live
        assert all(np.array_equal(obs[k], v) for k, v in current(game).items())
        decisions.append(plan)
    assert decisions[0] == decisions[1]
    assert len(samples) == 2 and samples[0] == samples[1]
    assert len(set(samples[0])) == decisions[0]["samples"] == 3

    for key, value in (("ascension", 19), ("floor", 55), ("final_act", 0), ("obs_overflow", 1)):
        scalars = obs["scalars"].copy()
        scalars[planner.s[key]] = value
        assert planner.plan(dict(obs, scalars=scalars), prior) is None
    assert planner.plan(dict(obs, monsters=np.zeros_like(obs["monsters"])), prior) is None
    assert planner.plan(obs, -1) is None
    assert len(samples) == 2


def test_compared_heart_games_preserve_the_prefix_and_outcomes():
    rows = {k: [] for k in ("dev", "new", "archive58", "final", "extra")}
    base, heart = (read(DATA / f"{arm}.jsonl.gz") for arm in ("base", "heart"))
    assert len({r["game_seed"] for r in heart}) == len(heart)
    for source, old, new in zip(entries(), base, heart, strict=True):
        record = comparison(source, {"base": old, "heart": new})
        for row in old, new:
            assert replay(row)["heart_reached"]
        for plan in new["heart_plans"]:
            assert plan["step"] >= new["start"]
            assert new["actions"][plan["step"]] == plan["pick"]
            assert any(o["action"] == plan["search_pick"] and o["covered"] for o in plan["options"])
            if keep_actor(plan["actor_wins"]):
                assert plan["reason"] == "keep_actor" and len(new["heart_plans"]) == 1
                assert new["actions"] == old["actions"]
            else:
                assert plan["pick"] == plan["search_pick"]
        assert not old["heart_plans"]
        panel = record["cohort"]
        if new["heart_killed"] and panel in ("dev", "final"):
            (live,) = read(DATA / f"live{new['index']}.jsonl.gz")
            assert live["actions"] == new["actions"]
            assert live["heart_plans"] == new["heart_plans"]
            assert replay(live)["heart_killed"]
        rows[panel if panel in rows else "archive58"].append(record)
    assert len(rows["archive58"]) == 58 and len(rows["dev"]) == 4 and len(rows["extra"]) == 39
    assert {k: summary(v) for k, v in rows.items()} == json.loads(
        (DATA / "summary.json").read_bytes()
    )
