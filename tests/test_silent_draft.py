from types import SimpleNamespace

import pytest

from scripts.silent_credit_train import ROOT, forks
from stsbot.a20.environment import Runs
from stsbot.a20.silent_draft import SilentDraft, draft


def offer(*names, floor=20, held=None):
    return {
        "names": [*names, ""],
        "choices": [*range(121, 121 + len(names)), 240],
        "up": [0] * (len(names) + 1),
        "floor": floor,
        "counts": held or {},
        "relics": [],
        "energy_master": 3,
    }


def test_prioritize_defense_and_drawing_after_early_damage_is_present():
    row = offer("Dagger Throw", "Backflip", floor=10, held={"Blade Dance": 2, "Strike_G": 5})
    assert draft(row, 122) == 121
    row["counts"]["Dash"] = 1
    assert draft(row, 121) == 122
    assert draft(offer("Flying Knee", "Acrobatics"), 121) == 122
    assert draft(offer("Flying Knee", "Slice"), 121) == 240


@pytest.mark.parametrize("payoff", ["Reflex", "Tactician"])
def test_discard_payoff_needs_multiple_enablers(payoff):
    row = offer("Quick Slash", payoff, held={"Dagger Throw": 1})
    assert draft(row, 122) == 240
    row["counts"]["Acrobatics"] = 1
    assert draft(row, 240) == 122


def test_poison_multiplier_does_not_replace_a_premium_pick():
    row = offer("Backflip", "Catalyst")
    assert draft(row, 121) == 121
    row["counts"]["Noxious Fumes"] = 1
    assert draft(row, 121) == 122
    row["names"][0] = "Wraith Form v2"
    assert draft(row, 121) == 121
    assert draft(row, 999) == 999


def test_live_draft_requires_a_complete_legal_offer():
    game = Runs(1, 0, character="silent", ascension=0)
    chooser = SilentDraft(game.schema)
    obs = {k: v[0] for k, v in game.observe().items()}
    assert chooser.choose(obs, 0) == 0
    args = SimpleNamespace(output=ROOT, shard=0, shards=1, repeats=1, seed=681201)
    world, _, row, _, _ = next(forks(args, game.schema, chooser.view))
    obs = {k: v[0].copy() for k, v in world.observation().items()}
    for prior in row["choices"]:
        action = chooser.choose(obs, prior)
        assert action == draft(row, prior)
        assert obs["mask"][action]
    obs["mask"][row["choices"][row["names"].index("")]] = 0
    assert chooser.choose(obs, row["prior"]) == row["prior"]
