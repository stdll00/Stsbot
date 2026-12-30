from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.silent_forecast import Run
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import actions_for, grid, name, train_parent
from scripts.silent_pairs_fit import DATA, aggregate, contrasts, fit
from scripts.silent_pairs_play import PublicRunner
from scripts.silent_pairs_probe import winning_edit
from scripts.silent_pairs_report import check_changes, search_summary
from scripts.verify_silent_pairs import Replay
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_pairs import alternative, context, gain, group, recommend


def offer():
    return {
        "names": ["Bane", "", "Footwork"],
        "up": [0, 0, 1],
        "choices": [101, 77, 102],
        "counts": {"Strike_G": 3},
        "floor": 22,
        "act": 2,
    }


def test_two_actions_are_always_the_prior_and_a_take_skip_contrast():
    row = offer()
    old = deepcopy(row)
    assert alternative(row, 101) == alternative(row, 102) == 77
    assert alternative(row, 77) == 102
    assert alternative(row, 100) is None  # a different reward, e.g. Singing Bowl
    assert alternative(None, 77) is None
    assert alternative(dict(row, names=["Bane", "Dash", "Footwork"]), 101) is None
    assert row == old


def test_reuse_single_changes_and_follow_the_next_offer_on_each_path():
    first = {
        "first": {"step": 1},
        "single": {"suffix": [7, 23, 24, 8]},
        "second": {"step": 4},
        "double": {"suffix": [9, 25]},
    }
    last = {"first": {"step": 2}, "single": {"suffix": [4]}}
    row = {"actions": [1, 2, 3], "branches": [first, last]}
    assert grid(row, 0) == ([row, last["single"]], [first["single"], first["double"]])
    assert actions_for(row, first, "single") == [1, 7, 23, 24, 8]
    assert actions_for(row, first, "double") == [1, 7, 23, 24, 9, 25]
    assert actions_for(row, last, "single") == [1, 2, 4]
    assert grid(row, 1) == ([row], [last["single"]])
    del first["second"], first["double"]
    assert grid(row, 0) == ([row, last["single"]], [first["single"]])


@pytest.mark.parametrize("split", ["eval", "game"])
def test_known_wins_and_evaluation_games_cannot_become_training_parents(split):
    with pytest.raises(ValueError, match="training parent"):
        train_parent({"index": 0, "split": split}, 0)


def test_real_seed_replays_shifted_offers_and_retains_skip_into_catalyst():
    (row,) = read(DATA / "example.jsonl.gz")
    assert row["split"] == "game" and not row["heart_killed"]
    replay = Replay()
    replay.search(row)
    assert replay.counts == {
        "parents": 1,
        "offers": 28,
        "trajectories": 55,
        "actions": 43519,
        "kills": 9,
    }
    roots = row["branches"]
    j = next(j for j, root in enumerate(roots) if root["first"]["step"] == 318)
    root = roots[j]
    assert root["first"]["floor"] == 27 and root["second"]["floor"] == 29
    assert name(root["first"], "prior") == "Backflip"
    assert name(root["first"], "other") == "SKIP"
    assert name(root["second"], "prior") == "Catalyst"
    assert [[r["floor"] for r in side] for side in grid(row, j)] == [[51, 33], [57, 56]]
    assert roots[j - 1]["second"]["floor"] == 29  # changed path bypasses floor 27
    roots[j - 1]["second"] = root["first"]
    with pytest.raises(ValueError, match="next offer"):
        replay.search(row)


def end(floor):
    return {
        "floor": floor,
        "outcome": "VICTORY" if floor == 57 else "DEATH",
        "heart_killed": int(floor == 57),
    }


def test_labels_compare_the_best_followup_on_each_side_and_keep_losing_games():
    first = dict(offer(), prior=102, other=77)
    second = dict(offer(), prior=77, other=102)
    row = dict(
        end(33),
        branches=[
            {"first": first, "single": end(25), "second": second, "double": end(57)},
            {"first": second, "single": end(51)},
        ],
    )
    pairs = [(m, a[0], b[0]) for m, _, a, b in contrasts(row)]
    assert pairs == [
        ("single", 33, 25),
        ("paired", 51, 57),
        ("paired", 25, 57),
        ("single", 33, 51),
        ("paired", 33, 51),
    ]
    del row["branches"][0]["double"]
    with pytest.raises(ValueError, match="Incomplete second"):
        aggregate([row])


def test_policy_has_no_access_to_hidden_continuations_and_abstains_on_weak_evidence():
    visible = offer()
    first = dict(visible, prior=102, other=77)
    row = dict(end(25), branches=[{"first": first, "single": end(51)}])
    policy = fit(aggregate([row] * 64), "paired", 1)
    assert recommend(visible, 102, policy) == 77
    assert (
        recommend(dict(visible, game_seed="secret", second={}, heart_killed=1), 102, policy) == 77
    )
    assert recommend(visible, 77, policy) == 77  # no support in this direction
    key = context(visible, 102, 77)
    assert recommend(visible, 102, dict(policy, margin=gain(key, policy))) == 102
    assert recommend(visible, 102, dict(policy, support={group(key): 31})) == 102
    assert recommend(None, 102, policy) == 102
    row["branches"][0]["single"] = end(25)
    ties = fit(aggregate([row] * 64), "paired", 0)
    assert np.allclose(list(ties["weights"].values()), 0)
    assert recommend(visible, 102, ties) == 102
    with pytest.raises(ValueError, match="margin"):
        fit(aggregate([row]), "paired", float("nan"))


def test_two_changes_can_save_a_seed_but_multiple_winning_branches_are_not_multiple_games():
    first = dict(offer(), prior=102, other=77)
    second = dict(offer(), prior=77, other=102)
    winning = {"first": first, "single": end(25), "second": second, "double": end(57)}
    row = dict(end(33), branches=[winning, winning])
    winners = []
    summary = search_summary([row], winners)
    assert winners == [row]
    assert summary["search"]["double_wins"] == 2
    assert summary["best_per_seed"]["one_edit"]["heart_killed"] == 0
    assert summary["best_per_seed"]["up_to_two_edits"]["heart_killed"] == 1
    assert winning_edit(row) == (first, "double")
    winning["single"] = end(57)
    assert winning_edit(row) == (first, "single")


def test_public_evaluation_forks_only_after_a_real_disagreement():
    (row,) = read(DATA / "example.jsonl.gz")
    game = Runs(1, 2026, character="silent")
    view = RewardView(game.schema)
    pilot = SimpleNamespace(
        game=game, plan=SimpleNamespace(rewards=view), route=False, battle=False, edits={}
    )
    offer = next(r["first"] for r in row["branches"] if r["first"]["step"] == 318)
    prior, other = offer["prior"], offer["other"]
    key = context(offer, prior, other)
    skip = {"weights": {"Backflip": -2}, "support": {group(key): 32}, "minimum": 32, "margin": 1}
    policies = {"combined": None, "single": skip, "paired": skip}
    runner = PublicRunner(pilot, policies)
    run = Run((0, tuple(policies)), int(row["game_seed"]), row["actions"][:318])
    runner.slots[0] = run
    obs = run.snapshot().observation()
    moves = [prior]
    runner.pause(obs, moves)
    assert not runner.ready  # no student corrections in a simulated slot
    runner.real[0] = True
    runner.pause(obs, moves)
    assert moves == [prior] and run.index == (0, ("combined",))
    assert len(runner.ready) == 1
    episode, move, child = runner.ready[0]
    assert child.index == (0, ("single", "paired")) and move == other
    assert child.actions == run.actions and child.actions is not run.actions
    assert episode is not run.episode and child.snapshot() is episode
    assert runner.changes[0, "paired"] == runner.changes[0, "single"] == [[318, prior, other]]
    child.actions.append(move)
    assert len(run.actions) == 318
    with pytest.raises(ValueError, match="Unexplained"):
        check_changes(dict(row, changes=[], actions=child.actions), row, skip, None)
