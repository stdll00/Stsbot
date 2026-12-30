"""Regression checks for the Silent Shield and Spear planner."""

import gzip
import json

import numpy as np
import pytest

from scripts.silent_copilot import current
from scripts.silent_forecast import Run
from stsbot.a20.environment import Runs
from stsbot.a20.heart_beam import V
from stsbot.a20.review import restore
from stsbot.a20.silent_shield import SilentShield


def checkpoint(index, reason):
    with gzip.open("experiments/silent-shield/dev.jsonl.gz", "rt", encoding="utf8") as f:
        row = next(r for r in map(json.loads, f) if r["index"] == index)
    plan = next(p for p in row["shield_plans"] if p["reason"] == reason)
    return Run(index, int(row["game_seed"]), row["actions"][: plan["step"]]).snapshot(), plan


@pytest.mark.parametrize(
    "index,dome,reason",
    [(1066, False, "break_surround"), (1155, True, "break_surround"), (1577, False, "preserve_hp")],
)
def test_public_search_preserves_live_game(index, dome, reason, monkeypatch):
    entry, saved = checkpoint(index, reason)
    game = Runs(1, 2026, character="silent")
    planner = SilentShield(game)
    roots, samples = game.env.pool_roots, []

    def public(slots, seeds, **options):
        assert seeds is not None
        samples.append(tuple(seeds))
        return roots(slots, seeds, **options)

    monkeypatch.setattr(game.env, "pool_roots", public)
    decisions = []
    for shuffle in (41, 89):
        other = entry.copy()
        other.determinize(shuffle)
        restore(game, other)
        obs = {k: v.copy() for k, v in current(game).items()}
        assert bool(obs["scalars"][planner.s["runic_dome"]]) == dome
        plan = planner.plan(obs, saved["prior"])
        assert plan and plan["reason"] == reason and obs["mask"][plan["pick"]]
        assert any(o["action"] == plan["pick"] and o["covered"] for o in plan["options"])
        assert not game.env.pool_live
        assert all(np.array_equal(obs[k], v) for k, v in current(game).items())
        decisions.append(plan)
    assert decisions[0] == decisions[1]
    assert len(samples) == 2 and samples[0] == samples[1]
    assert len(set(samples[0])) == decisions[0]["samples"]


def test_guarded_observations_never_start_search(monkeypatch):
    entry, saved = checkpoint(1066, "break_surround")
    game = Runs(1, 2026, character="silent")
    restore(game, entry)
    planner = SilentShield(game)
    obs, prior = current(game), saved["prior"]
    monkeypatch.setattr(planner, "_search", lambda *args: pytest.fail("Unexpected search"))
    for key, value in (("ascension", 19), ("floor", 56), ("final_act", 0), ("obs_overflow", 1)):
        state = obs["scalars"].copy()
        state[planner.s[key]] = value
        assert planner.plan(dict(obs, scalars=state), prior) is None
    assert planner.plan(dict(obs, monsters=np.zeros_like(obs["monsters"])), prior) is None
    forced = np.zeros_like(obs["mask"])
    forced[prior] = True
    assert planner.plan(dict(obs, mask=forced), prior) is None
    assert planner.plan(obs, -1) is None
    assert planner.plan(obs, int(np.flatnonzero(~obs["mask"].astype(bool))[0])) is None


def test_winning_lines_value_remaining_hp_and_potions_over_speed():
    game = Runs(1, 2026, character="silent")
    planner = SilentShield(game)
    planner._begin()
    out = game.env.alloc_pool_block(3)
    for table in ("scalars", "monsters", "potions", "events", "powers"):
        out[table].fill(0)
    out["events"][:, planner.clear] = 1
    out["scalars"][:, planner.s["hp"]] = (10, 30, 30)
    out["potions"][2, 0, planner.potion] = V["potion"].index("GhostInAJar")
    planner._values(out)
    best = np.full_like(planner.alive, -np.inf, dtype=float)
    # Earlier wins have higher default combat scores. Resource preservation
    # should reverse that ordering when entering the next fight.
    planner._record(
        best,
        np.zeros(3, int),
        np.arange(3),
        np.array([5000.0, 4900.0, 4800.0]),
        np.ones(3, bool),
        np.zeros(3, bool),
    )
    assert best[0, 0] < best[0, 1] < best[0, 2]
    assert planner.victories[0, :3].all()
