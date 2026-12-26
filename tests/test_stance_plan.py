import numpy as np
import pytest

from scripts import check_box, check_power, check_stance, seed_audit
from scripts.model_versions import check_versions, power_release, stance_release
from stsbot.a20.box_plan import BoxPlan
from stsbot.a20.environment import Runs
from stsbot.a20.review import V
from stsbot.a20.stance_plan import StancePlan
from stsbot.a20.tactics import SOURCE, VERB


def setup(*deck, kind="CARD_REWARD", mode="setup", offered=("Adaptation", "Consecrate")):
    schema = Runs(1, 0, character="watcher").schema
    verbs = ["SKIP", "SELECT_CARD", "SELECT_CARD", "CHOOSE_OPTION"]
    strategy = BoxPlan if mode in (*check_box.ARMS, "balanced", "slime") else StancePlan
    extra = {"attack_ids": check_box.attack_ids()} if mode == "slime" else {}
    policy = strategy({"v": V, "enums": schema.enums}, verbs, [0, 0, 1, 0], mode, **extra)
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


def test_guard_followup_requires_rush_and_protects_rare_options():
    for mode in ("setup", "guard", "light"):
        p, obs = setup("Tantrum", "InnerPeace", mode=mode, offered=("MentalFortress", "Consecrate"))
        assert bool(p.choose(obs, 2)) == (mode == "setup")
        obs["cards"][3, 0] = V["card"].index("Adaptation")
        assert p.choose(obs, 2)["stancePlan"] == "guard"
        obs["cards"][1, 0] = V["card"].index("Vault")
        assert p.choose(obs, 2) is None


def test_first_relic_and_deck_observation_are_required():
    p, obs = setup("Eruption", mode="tight")
    assert p.choose(obs, 2) is None
    obs["relics"][1, 0] = p.box
    assert p.choose(obs, 2) is None
    obs["relics"][0, 0], obs["relics"][1, 0] = p.box, 0
    assert p.choose(obs, 2)["action"] == 1
    obs["mask"][1] = 0
    assert p.choose(obs, 2) is None
    obs["mask"][1] = 1
    obs["scalars"][31] = 1
    assert p.choose(obs, 2) is None
    obs["scalars"][31] = 0
    obs["scalars"][3] = 53
    assert p.choose(obs, 2) is None


@pytest.mark.parametrize(("column", "threshold"), [(9, 4), (7, 6)])
def test_early_defense_and_damage_exceptions_count_cheap_sources(column, threshold):
    for mode in ("tight", "balanced", "mild"):
        p, obs = setup(
            *(["Defend_P"] * 11), mode=mode, offered=("CutThroughFate", "DeceiveReality")
        )
        obs["scalars"][2] = 1
        obs["scalars"][3] = 6
        obs["relics"][0, 0] = p.box
        obs["cards"][1, column] = threshold
        obs["cards"][2:4, column] = threshold
        obs["cards"][2:4, 5] = [1, 2]
        assert bool(p.choose(obs, 2)) == (mode == "tight")
        obs["cards"][3, 5] = 1
        assert bool(p.choose(obs, 2)) == (mode != "mild")
        obs["mask"][0] = 0
        assert p.choose(obs, 2) is None
        obs["mask"][0] = 1
        obs["relics"][1, 0] = V["relic"].index("Snecko Eye")
        assert p.choose(obs, 2) is None


def test_slime_saves_only_the_first_copy_of_an_act_one_attack():
    p, obs = setup(*(["Defend_P"] * 11), mode="slime", offered=("Wish", "JustLucky"))
    obs["relics"][0, 0] = p.box
    obs["scalars"][2] = 1
    obs["scalars"][3] = 11
    obs["scalars"][37] = V["encounter"].index("Slime Boss")
    assert p.choose(obs, 2) is None
    assert p.choose(obs, 0) is None
    obs["cards"][0, 7] = 10  # A non-attack can have a positive damage field.
    assert p.choose(obs, 1)["boxPlan"] == "skip"
    obs["cards"][2, 0] = V["card"].index("JustLucky")
    assert p.choose(obs, 2)["boxPlan"] == "skip"
    obs["cards"][2, 0] = V["card"].index("Defend_P")
    obs["scalars"][2] = 2
    assert p.choose(obs, 2)["boxPlan"] == "skip"
    obs["scalars"][2] = 1
    obs["scalars"][37] = V["encounter"].index("Hexaghost")
    assert p.choose(obs, 2)["boxPlan"] == "skip"


def test_damage_cycles_count_disjoint_spans_and_stop_at_resource_loss():
    # The fourth return starts a different two-card sequence on the same turn.
    plays = ["calm", "erupt"] * 3 + ["calm", "tantrum"] * 4 + [""]
    turn = [(i % 2, move, 39, 2, 740 - 9 * (i // 2)) for i, move in enumerate(plays)]
    assert list(check_power.repeated_moves(turn)) == [(0, 2, 3), (6, 2, 4)]
    for col, value in [(0, 99), (2, 38), (3, 1), (4, 735)]:
        changed = turn[:5]
        end = list(changed[-1])
        end[col] = value
        changed[-1] = tuple(end)
        assert not check_power.sustained(changed)
    assert not check_power.sustained(turn[:4])


def test_box_evaluation_and_heart_replay():
    data = check_box.verify()
    pool = check_box.paired_totals(data)
    assert pool["starts"] == 418 + 376 + 413
    assert pool["floors"]["57"] == [2, 5, 4, 1]
    assert pool["pWin"] == 0.375
    pilot = data["slime"]["combined"]
    assert pilot["starts"] == 121 and pilot["changed"] == 108
    assert pilot["floors"]["17"] == [94, 109, 19, 4]
    assert pilot["floors"]["56"] == [2, 2, 1, 1]
    assert pilot["floors"]["57"] == [0, 1, 1, 0]
    exploratory = data["hands"]["exploratory"]
    assert exploratory["starts"] == pool["starts"]
    assert exploratory["strata"] == {
        "withoutPair": {"below50": [9, 0], "hp50": [11, 0]},
        "withPair": {"below50": [8, 0], "hp50": [5, 5]},
    }
    fresh = data["hands"]["fresh"]
    assert fresh["starts"] == 357 + 368
    assert fresh["strata"]["withPair"]["hp50"] == [2, 0]
    assert len(fresh["details"]) == fresh["hearts"]["all"][0]
    assert sum(row["win"] for row in fresh["details"]) == fresh["hearts"]["all"][1]
    report = data["first"]
    assert report["combined"]["starts"] == 418
    assert check_box.select(report["development"]) == "tight"
    cycles = report["cycles"][1]
    assert [x["laps"] for x in cycles] == [3, 11]
    assert cycles[0]["hp"] == cycles[1]["hp"] == [39, 39]
    assert cycles[0]["block"][0] == 10 and cycles[-1]["block"][-1] == 222


def test_heart_turn_order():
    # First turn-two play in 15KKVS1WI511Z. Never pass the seed to the policy.
    seed = 3918782851682030044
    archive = seed_audit.read_rows(check_box.ROOT / "hands.jsonl.gz")
    actions = next(r["actions"] for r in archive if int(r["seed"]) == seed)
    at, end = 713, 724

    def turn(opening):
        game = Runs(1, 2026, [seed], character="watcher")
        for action in actions[:at]:
            game.step([action])
        moves = []
        for action in opening + actions[at + 3 : end]:
            obs = game.observe()
            assert obs["scalars"][0, [3, 9]].tolist() == [56, 2]
            assert obs["mask"][0, action]
            verb = VERB[action]
            if verb in ("PLAY", "SELECT_CARD"):
                moves.append(check_power.card(obs["cards"][0, SOURCE[action]]))
            else:
                moves.append((verb, action))
            game.step([action])
        obs = game.observe()
        assert obs["scalars"][0, [3, 9]].tolist() == [56, 3]
        assert obs["monsters"][0, 0, 3] == 701
        return moves, obs["scalars"][0, 4]

    before, old_hp = turn(actions[at : at + 3])
    after, new_hp = turn([16, 16, 30])
    assert before[:3] == ["Tantrum", "FearNoEvil+", "TalkToTheHand+"]
    assert after == [before[2], *before[:2], *before[3:]]
    assert (old_hp, new_hp) == (20, 32)
