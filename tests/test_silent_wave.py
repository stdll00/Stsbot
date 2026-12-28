import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import silent_ascent_eval
from scripts.silent_ascent import Choices
from stsbot.a20.environment import Runs
from stsbot.a20.route import EVENTS
from stsbot.a20.silent_potions import POTIONS
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB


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


def test_wave2_bandits_and_learned_rewards_require_legal_options(hallway):
    base, obs, schema = hallway
    rule = Choices(schema, "wave2")
    state, s = obs["scalars"], rule.reserve.s
    first, second = np.flatnonzero(VERB == "CHOOSE_OPTION")[:2]
    obs["mask"][:] = 0
    obs["mask"][[first, second]] = 1
    state[rule.kind] = schema.code("decision_kind", "EVENT")
    state[s["event_id"]] = EVENTS.index("Masked Bandits")
    assert rule.choose(obs, first) == second
    assert base.choose(obs, first) == first
    state[rule.kind] = schema.code("decision_kind", "BOSS_RELIC")
    state[s["floor"]] = 17
    obs["options"][SOURCE[first], 1] = RELICS.index("Black Star")
    obs["options"][SOURCE[second], 1] = RELICS.index("Fusion Hammer")
    assert rule.choose(obs, first) == second
    assert base.choose(obs, first) == first
    state[s["obs_overflow"]] = 1
    assert rule.choose(obs, first) == first
    state[s["obs_overflow"]] = 0
    obs["mask"][second] = 0
    assert rule.choose(obs, first) == first


def test_wave2_shopping_respects_poison_and_shop_inventory(hallway):
    _, obs, schema = hallway
    rule = Choices(schema, "wave2")
    shop = schema.code("decision_kind", "SHOP")
    craft = rule.policies[shop]
    obs["scalars"][rule.kind] = shop
    skip = np.flatnonzero(VERB == "SKIP")[0]
    buy, other = np.flatnonzero(VERB == "SELECT_CARD")[:2]
    potion = np.flatnonzero(VERB == "CHOOSE_OPTION")[0]
    obs["mask"][:] = 0
    obs["mask"][[buy, potion, skip]] = 1
    obs["cards"][:] = 0
    obs["cards"][SOURCE[buy], 0] = CARDS.index("Catalyst")
    obs["options"][SOURCE[potion], :2] = craft.potion, POTIONS.index("LiquidBronze")
    assert rule.choose(obs, skip) == potion
    obs["cards"][SOURCE[other], :2] = CARDS.index("Noxious Fumes"), craft.deck
    assert rule.choose(obs, skip) == buy
    obs["mask"][buy] = 0
    obs["scalars"][craft.s["floor"]] = 10
    assert rule.choose(obs, skip) == skip


def test_wave2_shop_distinguishes_deck_versions_from_copy_count(hallway):
    _, obs, schema = hallway
    rule = Choices(schema, "wave2")
    shop = schema.code("decision_kind", "SHOP")
    craft = rule.policies[shop]
    obs["scalars"][rule.kind] = shop
    buy = np.flatnonzero(VERB == "SELECT_CARD")[0]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    obs["mask"][:] = 0
    obs["mask"][[buy, skip]] = 1
    cards = obs["cards"]
    cards[:] = 0
    cards[SOURCE[buy], 0] = CARDS.index("Footwork")
    # Two unupgraded copies share a single deck row.
    cards[-1, :2] = CARDS.index("Footwork"), craft.deck
    cards[-1, schema.col("cards", "count")] = 2
    assert rule.choose(obs, skip) == buy
    cards[-2] = cards[-1]
    cards[-2, schema.col("cards", "upgrades")] = 1
    cards[-2, schema.col("cards", "count")] = 1
    assert rule.choose(obs, skip) == skip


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


def test_wave2_report_uses_all_the_same_starts_as_wave():
    import json

    from scripts.silent_wave_report import paired

    root = Path("experiments/silent-wave")
    report = json.loads((root / "fast2.json").read_text(encoding="utf8"))
    data = paired(root, [681300, 681301], 1024, baseline="wave", candidate="wave2")
    assert report["verified"] and data["total"] == report["total"]
    for seed in data["panels"]:
        for arm in ("wave", "wave2"):
            assert report["panels"][seed][arm]["metrics"] == data["panels"][seed][arm]["metrics"]
    assert data["total"]["wave2"]["metrics"]["clear"]["count"] == 875
    assert data["total"]["wave2"]["metrics"]["kill"]["count"] == 76


def test_first_difference_belongs_to_one_decision_even_after_the_policies_diverge():
    from scripts.silent_credit_eval import panel
    from scripts.silent_wave_report import first_differences

    root = Path("experiments/silent-wave")
    before, after = (panel(root, "fast-" + p, 0, 681300, 1024, None) for p in ("wave", "wave2"))
    schema = Runs(1, 0, character="silent", ascension=0).schema
    i = next(
        i
        for i, (a, b) in enumerate(zip(before, after, strict=True))
        if a["act"] < 4 and b["act"] == 4
    )
    left = [before[0], before[i]]
    right = [before[0], after[i]]
    result = first_differences(schema, left, right)
    assert result["same"] == 1
    assert len(result["changed"]) == 1
    key, group = next(iter(result["changed"].items()))
    assert key in ("EVENT/Masked Bandits", "SHOP", "BOSS_RELIC")
    assert group["runs"] == group["clear_gain"] == 1
    assert group["clear_loss"] == 0
    with pytest.raises(ValueError, match="identical decisions"):
        first_differences(schema, left, [dict(before[0], act=-1), after[i]])
    with pytest.raises(ValueError, match="Unpaired games"):
        first_differences(schema, left, [dict(before[0], game_seed="0"), after[i]])
