import numpy as np
import pytest

from scripts import check_stance
from scripts.model_versions import check_versions, power_release, stance_release
from stsbot.a20.environment import Runs
from stsbot.a20.review import V
from stsbot.a20.stance_plan import StancePlan


def setup(*deck, kind="CARD_REWARD", mode="setup", offered=("Adaptation", "Consecrate")):
    schema = Runs(1, 0, character="watcher").schema
    verbs = ["SKIP", "SELECT_CARD", "SELECT_CARD", "CHOOSE_OPTION"]
    policy = StancePlan({"v": V, "enums": schema.enums}, verbs, [0, 0, 1, 0], mode)
    obs = {
        "scalars": np.zeros(80, dtype=int),
        "mask": np.array([1, 1, 1, 0]),
        "cards": np.zeros((30, 15), dtype=int),
        "relics": np.zeros((2, 3), dtype=int),
        "options": np.zeros((1, 12), dtype=int),
    }
    obs["scalars"][0] = schema.code("decision_kind", kind)
    obs["scalars"][2] = 2
    for i, name in enumerate((*offered, *deck)):
        zone = policy.deck_loc if i >= 2 or kind == "DECK_SELECT" else 9
        obs["cards"][i, :5] = [V["card"].index(name.rstrip("+")), zone, i, 1, name.endswith("+")]
    obs["scalars"][33] = (obs["cards"][:, 1] == policy.deck_loc).sum()
    return policy, obs


def test_one_smith_away_pick_depends_on_cost_and_not_hp():
    policy, obs = setup("Eruption", "InnerPeace+")
    for hp in (1, 70):
        obs["scalars"][4] = hp
        decision = policy.choose(obs, 2)
        assert (decision["action"], decision["stancePlan"]) == (1, "rush")
    obs["mask"][1] = 0
    assert policy.choose(obs, 2) is None
    policy, obs = setup("Eruption", "Vigilance")
    assert policy.choose(obs, 2) is None
    obs["relics"][0, 0] = V["relic"].index("VioletLotus")
    assert policy.choose(obs, 2)["action"] == 1
    obs["scalars"][31] = 1
    assert policy.choose(obs, 2) is None
    obs["scalars"][31] = 0
    obs["scalars"][33] += 1
    assert policy.choose(obs, 2) is None


@pytest.mark.parametrize("relic", ["Snecko Eye", "Velvet Choker"])
def test_blocked_engines_and_large_decks(relic):
    policy, obs = setup("Tantrum", "InnerPeace", "Strike_P")
    obs["relics"][0, 0] = V["relic"].index(relic)
    assert policy.choose(obs, 2) is None
    obs["relics"][0, 0] = 0
    for size in (23, 24):
        obs["cards"][4, 3] = size - 2
        obs["scalars"][33] = size
        assert bool(policy.choose(obs, 2)) == (size < 24)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("InnerPeace", "calm"),
        ("FearNoEvil", "calm"),
        ("Tantrum", "wrath"),
        ("MentalFortress", "guard"),
    ],
)
def test_missing_piece_preserves_priority_cards_and_shop_purchase(name, reason):
    for kind in ("CARD_REWARD", "SHOP"):
        policy, obs = setup("Adaptation+", "Eruption", kind=kind, offered=(name, "Vault"))
        assert policy.choose(obs, 2) is None
        assert policy.choose(obs, 0)["stancePlan"] == reason
        obs["cards"][1, 0] = V["card"].index("Consecrate")
        assert bool(policy.choose(obs, 2)) == (kind == "CARD_REWARD")
        assert policy.choose(obs, 3) is None


def test_upgrade_only_when_eruption_bridges_the_energy_gap():
    for other in ("InnerPeace", "Vigilance"):
        policy, obs = setup(
            "Adaptation", other, kind="DECK_SELECT", offered=("Eruption", "Strike_P")
        )
        obs["scalars"][20] = policy.enums["select_purpose"].index("UPGRADE")
        assert bool(policy.choose(obs, 2)) == (other == "InnerPeace")
        obs["scalars"][23] = 1
        assert policy.choose(obs, 2) is None


@pytest.mark.parametrize("mode", ["setup", "trim", "both"])
def test_removal_skip_and_purge_are_experimental_arms_only(mode):
    policy, obs = setup(kind="DECK_SELECT", offered=("Adaptation", "Strike_P"), mode=mode)
    obs["scalars"][20] = policy.enums["select_purpose"].index("REMOVE")
    assert bool(policy.choose(obs, 1)) == (mode != "setup")
    obs["scalars"][38] = V["event"].index("Bonfire Elementals")
    assert policy.choose(obs, 1) is None
    deck = ("Adaptation", "Tantrum", "Consecrate+", "Strike_P")
    policy, obs = setup(*deck, mode=mode)
    assert bool(policy.choose(obs, 2)) == (mode != "setup")
    obs["mask"][0] = 0
    assert policy.choose(obs, 2) is None
    policy, obs = setup(*deck, mode=mode, kind="SHOP")
    obs["cards"][5, 3] = 12
    obs["scalars"][33] = 15
    obs["options"][0, 0] = policy.enums["option_kind"].index("SHOP_PURGE")
    assert policy.choose(obs, 0) is None
    obs["mask"][3] = 1
    assert bool(policy.choose(obs, 0)) == (mode != "setup")


def test_frozen_trial_and_public_examples():
    info = check_versions()
    check_stance.verify(info)
    release = stance_release(info, "watcher")
    base = power_release(info, "watcher")
    assert release == {
        **base,
        "version": "v1.15",
        "search": {**base["search"], "stancePlan": "setup"},
    }
    assert "stancePlan" not in base["search"]
    for hero in ("silent", "defect", "ironclad"):
        assert stance_release(info, hero) is None
    report = info["stanceTrial"]["watcher"]["report"]
    dev = report["development"]
    assert check_stance.select(dev) == "setup"
    dev["setup"]["floors"]["56"][1] -= 1
    assert check_stance.select(dev) == "trim"
