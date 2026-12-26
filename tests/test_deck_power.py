import numpy as np
import pytest

from scripts import check_power
from scripts.model_versions import boss_release, check_versions, power_release, search_release
from stsbot.a20.deck_power import DeckPower
from stsbot.a20.environment import Runs
from stsbot.a20.review import V


def setup(hero):
    schema = Runs(1, 0, character=hero).schema
    verbs = ["SKIP", "SELECT_CARD", "SELECT_CARD", "CHOOSE_OPTION"]
    policy = DeckPower({"v": V, "enums": schema.enums}, hero, verbs, [0, 0, 1, 0])
    obs = {
        "scalars": np.zeros(64, dtype=int),
        "mask": np.array([1, 1, 1, 0]),
        "cards": np.zeros((8, 15), dtype=int),
        "relics": np.zeros((1, 3), dtype=int),
    }
    obs["scalars"][0] = policy.kind.index("CARD_REWARD")
    return policy, obs


def put(obs, slot, name, count=1, zone=8):
    cards = obs["cards"]
    cards[slot, :5] = [V["card"].index(name.rstrip("+")), zone, slot, count, name.endswith("+")]
    obs["scalars"][33] = cards[cards[:, 1] == 8, 3].sum()


def test_hand_first_uses_legal_current_costs_and_observed_heart_powers():
    power, obs = setup("watcher")
    power.verbs = ["SKIP", "PLAY", "PLAY", "PLAY"]
    power.sources = [0, 0, 1, 2]
    s = obs["scalars"]
    s[0], s[3], s[4], s[7] = power.kind.index("COMBAT_TURN"), 56, 12, 1
    put(obs, 0, "Tantrum", zone=1)
    put(obs, 1, "TalkToTheHand", zone=1)
    put(obs, 2, "TalkToTheHand+", zone=1)
    obs["cards"][:3, 6] = [1, 0, 0]
    obs["powers"] = np.array(
        [[1, V["power"].index("BeatOfDeath"), 2], [1, V["power"].index("Artifact"), 0]]
    )
    assert power.hand_first(obs, 1) == 2
    assert power.hand_first(obs, 2) is None
    obs["mask"][3] = 1
    assert power.hand_first(obs, 1) == 3
    obs["powers"][1, 2] = 1
    assert power.hand_first(obs, 1) is None
    obs["powers"][1, 2] = 0
    for column, value in [(7, 0), (4, 2), (3, 55), (31, 1)]:
        old, s[column] = s[column], value
        assert power.hand_first(obs, 1) is None
        s[column] = old
    obs["mask"][2:] = 0
    assert power.hand_first(obs, 1) is None


def test_after_image_stacking_depends_on_owned_copies_and_legal_actions():
    power, obs = setup("silent")
    put(obs, 0, "After Image", zone=9)
    put(obs, 1, "Corpse Explosion", zone=9)
    put(obs, 2, "After Image+")
    for hp in (1, 68):
        obs["scalars"][4] = hp
        choice = power.choose(obs, 2)
        assert (choice["action"], choice["deckPower"], choice["gain"]) == (1, "image", 9)
    obs["mask"][1] = 0
    assert power.choose(obs, 2) is None
    obs["mask"][1] = 1
    put(obs, 2, "After Image+", count=2)
    assert power.choose(obs, 2) is None
    obs["scalars"][0] = power.kind.index("DECK_SELECT")
    obs["scalars"][20] = power.purpose.index("REMOVE")
    put(obs, 0, "After Image")
    put(obs, 1, "Strike_G")
    put(obs, 2, "After Image+")
    obs["mask"][0] = 0
    assert power.choose(obs, 1)["action"] == 2
    obs["scalars"][31] = 1
    assert power.choose(obs, 1) is None


def test_discard_and_energy_need_partners():
    deck = {"Reflex": 1, "Tactician+": 1, "Prepared": 1}
    assert DeckPower.evaluate("silent", deck, [])["discard"] == 0
    deck["Calculated Gamble+"] = 1
    score = DeckPower.evaluate("silent", deck, [])
    assert score["discard"] == 12 and score["redraw"] > 0


def test_watcher_costs_lotus_snecko_and_size_boundary():
    power, obs = setup("watcher")
    put(obs, 0, "Adaptation", zone=9)
    put(obs, 1, "EmptyFist", zone=9)
    put(obs, 2, "Vigilance")
    put(obs, 3, "Eruption+")
    put(obs, 4, "Strike_P", count=13)
    assert power.choose(obs, 2) is None
    obs["relics"][0, 0] = V["relic"].index("VioletLotus")
    assert power.choose(obs, 2)["action"] == 1
    obs["relics"][0, 0] = V["relic"].index("Snecko Eye")
    assert power.choose(obs, 2) is None
    obs["relics"][0, 0] = 0
    put(obs, 2, "FearNoEvil")
    assert power.choose(obs, 2)["action"] == 1
    put(obs, 4, "Strike_P", count=14)
    assert power.choose(obs, 2) is None
    put(obs, 4, "Strike_P", count=13)
    obs["scalars"][0] = power.kind.index("SHOP")
    obs["mask"][3] = 1
    assert power.choose(obs, 3) is None


def test_upgrade_completes_a_cycle_without_adding_a_card():
    power, obs = setup("watcher")
    obs["scalars"][0] = power.kind.index("DECK_SELECT")
    obs["scalars"][20] = power.purpose.index("UPGRADE")
    put(obs, 0, "Eruption")
    put(obs, 1, "Strike_P")
    put(obs, 2, "InnerPeace")
    put(obs, 3, "Adaptation")
    assert power.choose(obs, 2)["action"] == 1
    obs["scalars"][33] += 1
    assert power.choose(obs, 2) is None


def test_returned_hand_must_pay_for_itself_and_deal_real_damage():
    power, obs = setup("watcher")
    put(obs, 0, "Eruption+", zone=1)
    put(obs, 1, "InnerPeace", zone=1)
    obs["powers"] = np.array([[0, V["power"].index("Adaptation"), 2]])
    obs["potions"] = np.array([[0, 1]])
    obs["monsters"] = np.array([[1, 0, 0, 500]])
    obs["scalars"][[0, 4, 7, 9]] = [power.kind.index("COMBAT_TURN"), 68, 3, 2]
    score = power.combat(obs)
    batch = {k: np.repeat(v[None], 11, axis=0) for k, v in obs.items()}
    batch["monsters"][:, 0, 3] -= 20
    batch["scalars"][:, 10] += 2
    batch["cards"][0, :2] = obs["cards"][1::-1]
    batch["monsters"][1, 0, 3] = 500
    batch["scalars"][2, 7] -= 1
    batch["scalars"][3, 4] -= 2
    batch["scalars"][4, 9] += 1
    batch["scalars"][5, 61] += 1
    batch["potions"][6, 0, 1] = 0
    batch["cards"][7, 0, 1] = 2
    batch["cards"][8, 0, 6] += 1
    batch["scalars"][9, 31] = 1
    live = np.arange(11) != 10
    assert np.flatnonzero(score(batch, live)).tolist() == [0]


def test_repeated_play_sequence_has_to_work_twice_in_one_turn():
    turn = [
        (0, "Vigilance+", 68, 3, 723),
        (1, "Tantrum+", 68, 1, 723),
        (0, "Vigilance+", 68, 3, 711),
        (1, "Tantrum+", 68, 1, 711),
        (0, "", 68, 3, 699),
    ]
    assert check_power.sustained(turn)
    assert not check_power.sustained(turn[:-1])
    for i, column, value in [(3, 1, "Eruption+"), (4, 2, 67), (4, 3, 2), (4, 4, 711)]:
        changed = [list(row) for row in turn]
        changed[i][column] = value
        assert not check_power.sustained(changed)


def test_only_deployed_images_help_up_to_the_current_beat():
    power, obs = setup("silent")
    put(obs, 0, "After Image+", zone=1)
    obs["powers"] = np.array(
        [[0, V["power"].index("After Image"), 1], [1, V["power"].index("BeatOfDeath"), 2]]
    )
    score = power.combat(obs)
    powers = np.repeat(obs["powers"][None], 4, axis=0)
    powers[:, 0, 2] = [1, 2, 3, 2]
    gains = score({"powers": powers}, np.array([True, True, True, False]))
    assert gains[0] == gains[3] == 0 and gains[1] == gains[2] > 0
    obs["powers"][1, 2] = 1
    assert power.combat(obs) is None


def test_power_is_opt_in_and_all_published_results_are_reproducible():
    info = check_versions()
    assert power_release(info, "ironclad") is power_release(info, "defect") is None
    for hero, release in (("silent", search_release), ("watcher", boss_release)):
        assert info["models"][hero]["version"] == ("v1.17" if hero == "silent" else "v1.7")
        assert "deckPower" not in info["models"][hero]["search"]
        old = release(info, hero)
        assert power_release(info, hero) == {
            **old,
            "version": "v1.14",
            "search": {**old["search"], "deckPower": True},
        }
    check_power.verify(info)


def test_illegal_heart_demonstration_fails_closed():
    demo = check_power.read(check_power.ROOT / "demos.json")[0]
    with pytest.raises(ValueError, match="Missing Heart"):
        check_power.demonstration({**demo, "moves": [-1]})
    with pytest.raises(ValueError, match="Incomplete Heart"):
        check_power.demonstration({**demo, "moves": demo["moves"][:-1]})
