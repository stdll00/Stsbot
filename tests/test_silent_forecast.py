import gzip
import json
from collections import Counter, deque
from types import SimpleNamespace

import numpy as np
import pytest
from sts_env import eval_seed

from scripts.silent_forecast import DATA, Panel
from scripts.silent_horizon_fit import DRAWS, checked, fit, read
from scripts.verify_silent_forecast import check_panel, compare, replay, validate
from stsbot.a20.silent_forecast import Decision, combat_options, pick_card


def test_frozen_draft_is_reproducible_from_matched_futures():
    samples = (r for i in range(4) for r in read(DATA / f"cards-{i}.jsonl.gz"))
    policy = json.loads((DATA / "draft.json").read_text(encoding="utf8"))
    assert fit(samples) == policy
    assert policy["offers"] == 1280
    assert policy["branches"] == 15396


def test_card_credit_uses_the_same_world_skip_and_counts_losses():
    # The higher floor comes from the draw. It should cancel within each pair.
    worlds = [{"results": [[f, 1, "DEATH", 0], [f, 1, "DEATH", 0]]} for f in (8, 12, 15)]
    row = {"floor": 5, "names": ["Dash", ""], "worlds": worlds}
    assert fit([row])["values"]["Dash"] == 0
    worlds[0]["results"][0] = [6, 1, "DEATH", 0]
    assert fit([row])["values"]["Dash"] < 0
    with pytest.raises(ValueError):
        fit([dict(row, worlds=worlds[:-1])])
    worlds[0]["results"].pop(0)
    with pytest.raises((ValueError, IndexError)):
        fit([row])


def test_training_rejects_foreign_world_or_changed_offer(tmp_path):
    p = tmp_path / "rows.gz"
    expected = {"prior": 10, "choices": [10, 12], "worlds": []}
    seeds = list(range(DRAWS))
    for prior, schedule in [(10, [1, 2, 0]), (9, seeds)]:
        row = dict(expected, prior=prior, worlds=[{"seed": str(x)} for x in schedule])
        p.write_bytes(gzip.compress(json.dumps(row).encode()))
        with pytest.raises(ValueError):
            list(checked([(None, expected, seeds)], p))


def test_draft_protects_scaling_full_damage_decks_and_non_card_rewards():
    row = {
        "floor": 2,
        "names": ["", "Backstab", "After Image"],
        "choices": [1, 2, 3],
        "counts": {"Strike_G": 5},
        "up": [0, 0, 0],
    }
    values = {"Backstab": 9}
    assert pick_card(row, 1, values) == 2
    assert pick_card(row, 1, {"Backstab": 2}) == 1
    assert pick_card(row, 3, values) == 3
    assert pick_card(row, 99, values) == 99
    assert pick_card(dict(row, counts={"Blade Dance": 3}), 1, values) == 1
    assert pick_card(dict(row, floor=16), 1, values) == 1


def test_combat_pruning_retains_targets_and_distinct_versions():
    # PLAY indexes 2/9 are two copies aimed at monster zero. Move 3 changes target.
    cards = np.zeros((3, 15), dtype=np.int32)
    cards[:, 0] = 1
    cards[:, 2] = [0, 1, 2]
    cards[2, 4] = 1
    obs = {"cards": cards, "cards_b": np.zeros((3, 12), dtype=np.int32), "mask": np.ones(20, bool)}
    assert combat_options(obs, 2, [9, 0, 3, 16, -1], idle=False) == (2, 3, 16)
    assert combat_options(obs, 2, [0, 9, 3, 16], idle=True) == (2, 0, 3)
    cards[1, 6] = 2
    assert combat_options(obs, 2, [9], idle=False) == (2, 9)
    cards[1, 6] = 0
    obs["cards_b"][1, 4] = 1
    assert combat_options(obs, 2, [9], idle=False) == (2, 9)


@pytest.mark.parametrize("trials", range(2, 17))
def test_map_screen_never_discards_an_exit_that_can_meet_the_threshold(trials):
    d = Decision(5, 0, (1, 2), False)
    n = d.screen_size(trials)
    for a in range(n + 1):
        for b in range(n + 1):
            x = np.zeros((2, trials, 3), int)
            x[0, :a, 0] = 1
            x[1, :b, 0] = 1
            x[1, n:, 0] = 1  # Best possible outcome for the challenger.
            if d.select(x) == 1:
                assert d.survivors(x[:, :n], trials) == [0, 1]


def test_survival_first_and_threshold_relic_exception():
    d = Decision(6, 1, (2, 4), False)
    x = np.array([[[1, 12, 0], [1, 20, 0]], [[1, 8, 0], [1, 15, 0]]])
    assert d.survivors(x, 4) == [0]
    special = Decision(6, 1, (2, 4), True)
    assert special.survivors(x, 4) == [0, 1]
    assert special.select(x[::-1]) == 0
    assert d.select(x[::-1]) == 1
    x[1, 1] = [1, 99, 0]
    x[1, 0] = [0, 0, 0]
    assert d.select(x) == 0
    assert d.select(x[::-1]) == 1
    x[1] = x[0]
    assert d.select(x) == 0


def test_potion_saving_is_not_pruned_on_hp_alone():
    d = Decision(8, 1, (1, 2), False)
    x = np.array([[[1, 12, 1], [1, 20, 1]], [[1, 10, 0], [1, 18, 0]]])
    assert d.survivors(x, 4) == [0, 1]
    assert d.select(x) == 1


class Snapshot:
    def copy(self):
        return SimpleNamespace(determinize=lambda seed: setattr(self, "draws", self.draws + [seed]))

    def __init__(self):
        self.draws = []


def test_paired_samples_never_touch_actual_state_and_resume_once_out_of_order():
    actual = Snapshot()
    run = SimpleNamespace(snapshot=lambda: actual, actions=[2, 3], episode=actual, forecasts=[])
    d = Decision(6, 1, (21, 22, 23), False)
    p = Panel(run, d, 4)
    first = list(p.tasks())
    assert len(first) == 6
    assert first[0][0] is first[2][0] and first[0][0] is not first[3][0]
    assert all(ep is not actual for ep, _, _ in first)
    ready = deque()
    for _, _, (_, k, j) in reversed(first):
        p.complete(k, j, 1, [18, 12, 24][k], ready)
    second = list(ready)
    ready.clear()
    assert [m for _, m, _ in second] == [21, 23, 21, 23]
    for _, _, (_, k, j) in reversed(second):
        p.complete(k, j, 1, [18, 12, 24][k], ready)
    assert list(ready) == [(actual, 23, run)]
    assert actual.draws == d.seeds(2, 4)
    assert len(set(actual.draws)) == 4
    assert not set(actual.draws).intersection(d.seeds(3, 4))
    log = run.forecasts[0]
    assert check_panel(d, 4, log["results"]) == log["pick"] == 2
    log["results"][1].append([1, 40, 0])
    with pytest.raises(ValueError, match="pruning"):
        check_panel(d, 4, log["results"])


def test_replay_and_evaluation_refuse_mislabeled_or_incomplete_runs():
    row = next(read(DATA / "parents.jsonl.gz"))
    replay([row], Counter())
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay([dict(row, heart_killed=1)], Counter())
    with pytest.raises(ValueError, match="unpaired"):
        validate(row, 123, 0)
    record = dict(row, game_seed=str(eval_seed(123, 0)), seed=123, split="eval", swap=False)
    assert validate(record, 123, 0) == ("control", False, 4)
    with pytest.raises(ValueError, match="unpaired"):
        validate(record, 123, 1)


def test_comparison_separates_heart_reach_from_kill():
    a = np.zeros((3, 8), bool)
    a[1, -2:] = True
    b = a.copy()
    b[1, -1] = False
    b[0, -2] = True
    stats = compare(a, b)
    assert stats["56"]["gain"] == 1
    assert stats["heart_killed"] == {"gain": 0, "loss": 1, "p": 1.0}
