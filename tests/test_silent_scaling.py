import pytest

from stsbot.a20.silent_scaling import scaling


def offer(*names, deck=None, floor=40, boss="Donu and Deca"):
    return {
        "names": [*names, ""],
        "choices": [*range(121, 121 + len(names)), 240],
        "up": [0] * (len(names) + 1),
        "floor": floor,
        "boss": boss,
        "counts": deck or {},
        "relics": [],
        "energy_master": 3,
    }


def test_defend_early_damage_and_premium_prior():
    cards = offer("Poisoned Stab", "Footwork", floor=4)
    assert scaling(cards, 121) == 121
    assert scaling(cards, 999) == 999
    cards = offer("Adrenaline", "Catalyst", deck={"Deadly Poison": 1})
    assert scaling(cards, 121) == 121


def test_poison_multiplier_and_burst_require_a_source():
    cards = offer("Backflip", "Burst", "Catalyst")
    assert scaling(cards, 121) == 121
    cards["counts"]["Deadly Poison"] = 1
    assert scaling(cards, 121) == 123
    cards = offer("Backflip", "Burst", "Burst", deck={"Deadly Poison": 1, "Catalyst": 1})
    cards["up"][2] = 1
    assert scaling(cards, 121) == 123


def test_play_limit_discourages_unscaled_shivs_only_against_time_eater():
    cards = offer("Blade Dance", "Slice")
    assert scaling(cards, 121) == 121
    cards["boss"] = "Time Eater"
    assert scaling(cards, 121) == 240
    cards["counts"]["Accuracy"] = 1
    assert scaling(cards, 121) == 121


@pytest.mark.parametrize("name", ["Dagger Throw", "Dagger Spray", "Caltrops", "Prepared"])
def test_trim_repeats_after_act_one(name):
    cards = offer(name, deck={name: 1})
    assert scaling(cards, 121) == 240
    cards["floor"] = 9
    assert scaling(cards, 121) == 121
