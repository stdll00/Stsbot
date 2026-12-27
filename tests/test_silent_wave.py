import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import silent_ascent_eval
from scripts.silent_ascent import Choices
from stsbot.a20.environment import Runs
from stsbot.a20.route import EVENTS
from stsbot.a20.silent_potions import POTIONS
from stsbot.a20.tactics import SOURCE, VERB


@pytest.fixture()
def hallway():
    game = Runs(1, 0, character="silent", ascension=0)
    policy = Choices(game.schema, "wave")
    reserve = policy.reserve
    obs = {k: v[0].copy() for k, v in game.observe().items()}
    for key, value in {
        "decision_kind": reserve.combat,
        "room_kind": reserve.hall,
        "act": 2,
        "floor": 28,
        "hp": 28,
        "block": 4,
        "incoming_max": 12,
    }.items():
        obs["scalars"][reserve.s[key]] = value
    obs["potions"][:3, reserve.potion] = [
        POTIONS.index(p) for p in ("Weak Potion", "Dexterity Potion", "Fire Potion")
    ]
    obs["mask"][:] = 0
    obs["mask"][reserve.drinks[SOURCE[reserve.drinks] < 3]] = 1
    return policy, obs, game.schema


def test_ghosts_only_changes_wave_when_declining_is_legal(hallway):
    rule, obs, schema = hallway
    st, s = obs["scalars"], rule.reserve.s
    st[rule.kind] = schema.code("decision_kind", "EVENT")
    st[s["event_id"]] = EVENTS.index("Ghosts")
    take, decline = np.flatnonzero(VERB == "CHOOSE_OPTION")[:2]
    obs["mask"][:] = 0
    obs["mask"][[take, decline]] = 1
    assert rule.choose(obs, take) == decline
    prior = Choices(schema, "a0")
    assert prior.choose(obs, decline) == take and prior.reserve is None
    obs["mask"][decline] = 0
    assert rule.choose(obs, take) == take
    obs["mask"][decline] = 1
    st[s["ascension"]] = 1
    assert rule.choose(obs, take) == take


def test_reserve_removes_all_targets_and_keeps_original_mask(hallway):
    rule, obs, _ = hallway
    drinks = rule.reserve.drinks
    before = obs["mask"].copy()
    mask = rule.reserve.restrict(obs, drinks[0])
    assert not mask[drinks[SOURCE[drinks] < 2]].any()
    assert mask[drinks[SOURCE[drinks] == 2]].all()
    assert np.array_equal(obs["mask"], before)
    assert rule.reserve.restrict(obs, np.flatnonzero(mask)[0]) is None
    obs["mask"][mask != 0] = 0
    assert rule.reserve.restrict(obs, drinks[0]) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ascension", 1),
        ("final_act", 0),
        ("runic_dome", 1),
        ("obs_overflow", 1),
        ("incoming_max", 13),
        ("floor", 16),
        ("floor", 50),
    ],
)
def test_reserve_never_restricts_unsafe_or_unsupported_positions(hallway, field, value):
    rule, obs, _ = hallway
    obs["scalars"][rule.reserve.s[field]] = value
    assert rule.reserve.restrict(obs, rule.reserve.drinks[0]) is None


def test_retry_scores_only_active_hallway_subset(hallway):
    rule, obs, schema = hallway
    batch = {k: np.stack([v, v, v]) for k, v in obs.items()}
    batch["scalars"][2, rule.reserve.s["room_kind"]] = schema.code("room_symbol", "ELITE")
    moves = np.full(3, rule.reserve.drinks[0])
    old = moves.copy()

    def infer(view):
        assert len(view["mask"]) == 1
        assert not view["mask"][0, old[0]]
        return view["mask"].argmax(1)

    rule.reserve.retry(batch, np.array([True, False, True]), moves, infer)
    assert (moves != old).tolist() == [True, False, False]
    assert batch["mask"][0, old[0]] and batch["mask"][0, moves[0]]


@pytest.mark.parametrize("args", [["wave_spear", "--ladder"], ["wave_craft"], ["a0_wave"]])
def test_browser_disallows_mixed_or_non_a0_presets(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["silent_ascent_eval", *args])
    with pytest.raises(SystemExit) as exc:
        silent_ascent_eval.main()
    assert exc.value.code == 2


def test_paired_archive_counts_and_replay_a_potion_change():
    from scripts.silent_ascent_report import replay
    from scripts.silent_credit_eval import panel
    from scripts.silent_wave_report import paired

    root = Path("experiments/silent-wave")
    total = paired(root, [681300, 681301], 1024)["total"]
    assert total["wave"]["n"] == 2048
    assert not total["wave"]["gate"]["promote"]
    for k, outcome in total["wave"]["metrics"].items():
        before = total["a0"]["metrics"][k]["count"]
        assert outcome["count"] == before + outcome["gain"] - outcome["loss"]
    assert total["wave"]["metrics"]["clear"]["count"] == 801
    runs = panel(root, "fast-wave", 0, 681300, 1024, None)
    row = next(r for r in runs if r["interventions"]["combat"])
    rule = Choices(Runs(1, 0, character="silent", ascension=0).schema, "wave")
    checks = replay([row], rule)
    assert checks["interventions"]["USE_POTION"] == len(row["interventions"]["combat"])
    change = row["interventions"]["combat"][0]
    change[1] = change[2]
    with pytest.raises(ValueError, match="Potion retry"):
        replay([row], rule)
