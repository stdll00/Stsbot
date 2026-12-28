import gzip
import json
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
from sts_env import eval_seed

from scripts.silent_credit_fit import fit, fit_folds, measure, pairs, read, targets
from scripts.silent_credit_train import ROOT, forks
from scripts.silent_offers import learn_rewards, reward_policy
from scripts.silent_progress import learn, progress, train
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView, advantages, design, recommend

LOSS = [33, 2, "DEATH", 0]
CLEAR = [54, 4, "DEATH", 0]


def offer(*results):
    return {
        "floor": 22,
        "act": 2,
        "energy_master": 3,
        "hp": 40,
        "max_hp": 70,
        "deck_size": 12,
        "counts": {"Strike_G": 5, "Defend_G": 5, "Survivor": 1, "Neutralize": 1},
        "upgraded": 0,
        "boss": "Champ",
        "relics": [],
        "names": ["Backflip", "Poisoned Stab", ""],
        "choices": [121, 122, 240],
        "up": [0, 0, 0],
        "prior": 122,
        "worlds": [{"results": list(results)}],
    }


def test_new_reward_policy_uses_the_clear_and_heart_objective():
    row = offer(CLEAR, LOSS, [55, 4, "VICTORY", 1])
    policy = reward_policy([row], ridge=1, margin=0)
    assert recommend(row, row["prior"], policy)[0] == row["choices"][2]
    # All actions reach the same milestone if the runs are equally good.
    tied = offer(CLEAR, CLEAR, CLEAR)
    assert not any(reward_policy([tied])["weights"].values())


def test_progress_averages_all_worlds_and_keeps_failed_continuations():
    sample = offer([28, 2, "DEATH", 0], [50, 3, "TURN_CAP", 0], [55, 4, "VICTORY", 1])
    sample["worlds"] += offer([38, 3, "DEATH", 0], [51, 3, "VICTORY", 0], CLEAR)["worlds"]
    np.testing.assert_array_equal(
        progress(sample),
        [[1, 0.5, 0, 0, 0, 0], [1, 1, 1, 0.5, 0, 0], [1, 1, 1, 1, 0.5, 0.5]],
    )


def test_earlier_generation_is_weighted_in_every_fold_and_not_scored():
    old = offer(LOSS, LOSS, CLEAR)
    later = [offer(CLEAR, LOSS, LOSS), offer(LOSS, CLEAR, LOSS)]
    groups = [[r] for r in later]
    folds, full = fit_folds(groups, 2, history=[old, old], history_weight=0.5)
    assert folds == [fit([r, old], 2) for r in later[::-1]]
    assert full == fit([*later, old], 2)
    for invalid in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="history"):
            fit_folds(groups, 2, history=[old], history_weight=invalid)
    tied = [dict(offer(LOSS, LOSS, LOSS), parent=i) for i in range(5)]
    learned = learn([old] * 300, tied)
    assert learned["cross_validation"]["changes"] == 5
    assert learned["cross_validation"]["clear_gain"] == 0
    assert learned["by_change"]["Poisoned Stab"]["skip"]["changes"] == 5


def test_progress_refuses_to_score_the_same_training_seed_twice(tmp_path):
    with pytest.raises(ValueError, match="must differ"):
        train(tmp_path, 13, 13)


def test_win_objective_does_not_reward_later_deaths():
    rows = [dict(offer([50, 3, "DEATH", 0], LOSS, LOSS), parent=i) for i in range(20)]
    history = [offer(LOSS, LOSS, LOSS)]
    policy = learn(history, rows, objective="win")["policy"]
    assert policy["margin"] == 1.5
    assert not any(policy["weights"].values())
    assert any(learn(history, rows)["policy"]["weights"].values())


def test_new_reward_policy_holds_out_all_actions_of_a_parent():
    rows = [dict(offer(CLEAR, LOSS, LOSS), parent=i) for i in range(20)]
    data = learn_rewards(rows)
    assert data["cross_validation"]["clear_gain"] == len(rows)
    assert data["by_act"]["2"]["clear_loss"] == 0
    assert data["by_change"]["Poisoned Stab"]["Backflip"] == data["cross_validation"]
    assert data["policy"]["margin"] == 4
    # Repeated evidence confined to one parent must not predict that
    # parent's own rewards. Other parents have no win differences.
    repeated = [dict(offer(CLEAR, LOSS, LOSS), parent=0) for _ in range(20)]
    tied = [dict(offer(LOSS, LOSS, LOSS), parent=i) for i in range(1, 5)]
    held_out = learn_rewards(repeated + tied)
    assert not held_out["cross_validation"]["clear_gain"]
    assert any(held_out["policy"]["weights"].values())


def test_chunked_fits_match_the_direct_solution_with_unequal_world_counts():
    rows = [offer(CLEAR, LOSS, LOSS), offer(LOSS, LOSS, CLEAR)]
    rows[0]["worlds"] *= 2
    groups = [[rows[0]] * 385, [rows[1]] * 16]

    def encode(row):
        return [{"take": 1.0}, {}, {"skip": 1.0}]

    folds, full = fit_folds(groups, 2, encode=encode)
    assert folds == [fit(group, 2, encode=encode) for group in groups[::-1]]
    # Build the unsplit, explicitly repeated design as an independent reference.
    x = np.array([[1, 0], [0, 0], [0, 1]], dtype=float)
    x -= x.mean(0)
    y = np.array([1, 0, 0]) * (385 * 2) + np.array([0, 0, 1]) * 16
    expected = np.linalg.solve((385 * 2 + 16) * x.T @ x + 4 * np.eye(2), 0.9 * x.T @ y)
    assert [full["take"], full["skip"]] == pytest.approx(expected)

    with pytest.raises(ValueError, match="alternatives"):
        fit([dict(rows[0], choices=[121])], encode=lambda row: [{"take": 1}])


@pytest.mark.parametrize("winner", [0, 1, 2])
def test_credit_can_favor_either_card_or_skip(winner):
    row = offer(*(CLEAR if i == winner else LOSS for i in range(3)))
    policy = {"first_floor": 1, "margin": 0, "weights": fit([row], ridge=1)}
    action, gain = recommend(row, row["prior"], policy)
    assert action == row["choices"][winner]
    assert (gain > 0) == (winner != 1)
    assert advantages(row, policy)[2] == 0
    assert measure([row], policy)["delta"]["clear"] == int(winner != 1)
    assert recommend(row, row["prior"], dict(policy, margin=gain)) == (row["prior"], 0)
    assert recommend(row, row["prior"], dict(policy, first_floor=34)) == (row["prior"], 0)
    assert recommend(row, 999, policy) == (999, 0)


def test_between_run_strength_does_not_give_credit_to_tied_moves():
    strong = offer(CLEAR, CLEAR, CLEAR)
    weak = offer(LOSS, LOSS, LOSS)
    weak.update(hp=1, names=["Dagger Throw", "Noxious Fumes", ""])
    assert not any(fit([strong, weak]).values())
    # Training outcomes, parent identity, original action and RNG are not live inputs.
    assert design(strong) == design(dict(strong, prior=240, parent=3, step=7, worlds=[]))


def test_worlds_are_paired_before_counting_gains_and_losses():
    row = offer(CLEAR, LOSS, LOSS)
    row["worlds"].append({"results": [LOSS, [55, 4, "VICTORY", 1], CLEAR]})
    np.testing.assert_allclose(targets(row), [[0.5, 0.5, 0.5, 0], [0.5] * 4, [0.5, 0.5, 0.5, 0]])
    assert pairs([row]) == {
        "Backflip": {"gained": 1, "tied": 0, "lost": 1},
        "Poisoned Stab": {"gained": 0, "tied": 2, "lost": 0},
    }
    row["worlds"][0]["results"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        targets(row)
    with pytest.raises(ValueError, match="Missing skip"):
        targets(dict(row, names=["Backflip", "Poisoned Stab", "Dagger Throw"]))


def test_real_card_and_skip_siblings_share_the_same_public_state():
    game = Runs(4, 0, character="silent", ascension=0)
    view = RewardView(game.schema)
    args = SimpleNamespace(output=ROOT, shard=0, shards=1, repeats=2, seed=681201)
    tasks = list(islice(forks(args, game.schema, view), 8))
    row = tasks[0][2]
    assert row["names"] == ["Backstab", "Dodge and Roll", "Backflip", ""]
    assert len({world["seed"] for world in row["worlds"]}) == 2
    for k in range(2):
        siblings = tasks[4 * k : 4 * (k + 1)]
        assert [task[1] for task in siblings] == row["choices"]
        for i, (world, choice, parent, results, j) in enumerate(siblings):
            assert parent is row and results is row["worlds"][k]["results"] and i == j
            assert world is siblings[0][0]
            obs = world.observation()
            assert obs["mask"][0, choice]
            assert view.describe(obs, 0)["names"] == row["names"]
            game.env.load_episode(i, world)
        result = game.step(row["choices"])
        sizes = result["scalars"][:, view.s["deck_size"]]
        assert (sizes - row["deck_size"]).tolist() == [1, 1, 1, 0]


def test_fit_rejects_a_held_out_seed(tmp_path):
    with gzip.open(tmp_path / "parents.jsonl.gz", "wt") as stream:
        json.dump({"index": 0, "ascension": 0, "game_seed": str(eval_seed(681201, 0))}, stream)
    with pytest.raises(ValueError, match="training parent"):
        read(tmp_path, 681201, 1)


def test_fit_checks_the_offered_cards_against_the_parent_trace(tmp_path):
    with (
        gzip.open(ROOT / "parents.jsonl.gz", "rb") as source,
        gzip.open(tmp_path / "parents.jsonl.gz", "wb") as dest,
    ):
        dest.write(source.readline())
    schema = Runs(1, 0, character="silent", ascension=0).schema
    args = SimpleNamespace(output=tmp_path, shard=0, shards=1, repeats=1, seed=681201)
    row = next(forks(args, schema, RewardView(schema)))[2]
    row["worlds"][0]["results"] = [LOSS] * len(row["choices"])

    def load(*rows):
        with gzip.open(tmp_path / "branches-0.jsonl.gz", "wt") as stream:
            for r in rows:
                print(json.dumps(r), file=stream)
        return read(tmp_path, args.seed, 1)

    assert load(row) == [row]
    with pytest.raises(ValueError, match="Duplicate"):
        load(row, row)
    row["names"][0] = "Adrenaline"
    with pytest.raises(ValueError, match="Offer differs"):
        load(row)
