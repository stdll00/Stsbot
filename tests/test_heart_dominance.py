"""Only ordinary damage can be discarded between equivalent simulated positions."""

import numpy as np
import pytest

from stsbot.a20.environment import Runs
from stsbot.a20.heart_dominance import HeartDominance
from stsbot.a20.review import V


@pytest.fixture
def wave(monkeypatch):
    game = Runs(1, 2026, character="silent")
    schema = game.schema
    out = schema.alloc_rows(5, schema.obs_tables)
    for array in out.values():
        array.fill(0)
    states = out["scalars"]
    states[:, schema.col("scalars", "decision_kind")] = schema.code("decision_kind", "COMBAT_TURN")
    states[:, schema.col("scalars", "hp")] = [2, 2, 8, 5, 8]
    for key in ("hp_lost_this_combat", "damage_taken_this_combat"):
        states[:, schema.col("scalars", key)] = [6, 6, 0, 3, 0]
    slots = np.arange(len(states))
    worlds = np.zeros((len(states), 2), dtype=np.uint64)
    monkeypatch.setattr(game.env, "pool_world_sig", lambda ids: worlds[ids])
    return (
        HeartDominance(game),
        out,
        slots,
        np.zeros(len(states), dtype=int),
        np.ones(len(states), dtype=bool),
        worlds,
    )


def test_extra_hp_survives_but_ties_remain(wave):
    rule, out, slots, sample, live, worlds = wave
    assert sorted(rule(out, slots, sample, live)) == [0, 1, 3]
    assert rule.pruned == 3
    worlds[0, 0] = 23
    sample[1] = 1
    assert rule(out, slots, sample, live) == [3]
    live[3] = False
    assert not rule(out, slots, sample, live)
    assert rule.pruned == 4


@pytest.mark.parametrize(
    "table,offset",
    [
        ("cards", (12, 0)),
        ("cards", (0, 4)),
        ("cards_b", (0, 4)),
        ("relics", (0, 0)),
        ("relics", (0, 1)),
        ("potions", (0, 1)),
        ("powers", (0, 2)),
        ("monsters", (0, 6)),
        ("mask", (10,)),
        ("scalars", (5,)),
        ("scalars", (6,)),
        ("scalars", (7,)),
        ("scalars", (9,)),
        ("scalars", (31,)),
    ],
)
def test_different_public_states_are_incomparable(wave, table, offset):
    rule, out, slots, sample, live, _ = wave
    # Even if the cheap grouping key collides the actual data must match.
    out[table][(0, *offset)] += 1
    assert sorted(rule(out, slots, sample, live)) == [1, 3]


@pytest.mark.parametrize("special", ["Red Skull", "Lizard Tail", "Runic Cube", "FairyPotion"])
def test_damage_triggers_and_revival_do_not_merge(wave, special):
    rule, out, slots, sample, live, _ = wave
    if special == "FairyPotion":
        out["potions"][:, 0, 1] = V["potion"].index(special)
    else:
        out["relics"][:, 0, 0] = V["relic"].index(special)
    assert not rule(out, slots, sample, live)
    assert not rule.pruned
