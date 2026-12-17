"""Reproduce actual mistakes, including a case where playing Defend backfires."""

import csv
from pathlib import Path

import numpy as np
import pytest
from sts_env._native import EnvEpisode

from stsbot.a20 import heart, review
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.key_audit import first_change
from stsbot.a20.keys import KeyGuard
from stsbot.a20.rescue import END, Rescue
from stsbot.a20.turn import PatternSearch

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / review.SOURCE.parent
MODEL = ROOT / review.MODEL


@pytest.fixture(scope="module")
def losses():
    rows = heart.read_records([ROOT / review.SOURCE], MODEL, 2026, character="ironclad")
    with (FOLDER.parent / "comparison/paired.csv").open() as f:
        reference = [r for r in csv.DictReader(f) if r["student"] == "0"]
    for record, old in zip(rows, reference, strict=True):
        assert not record["heart_killed"]
        assert record["index"] == int(old["index"])
        assert record["game_seed"] == int(old["game_seed"])
        assert record["last_encounter"] == old["student_last"]
    return {r["index"]: r for r in rows}


def state_before(record, step):
    episode = EnvEpisode(CONFIG, record["game_seed"])
    for a in record["actions"][:step]:
        episode.step(a)
    game = Runs(1, record["seed"])
    review.restore(game, episode)
    return game


@pytest.mark.parametrize(
    ("index", "step", "reason"),
    [(10487, 885, "smoke"), (11298, 1017, "route"), (14896, 670, "sapphire"), (19718, 911, "ruby")],
)
def test_last_key_opportunities_use_only_legal_alternatives(losses, index, step, reason):
    record = losses[index]
    game = state_before(record, step)
    guard = KeyGuard(game.schema)
    assert first_change(record, guard) == (step, reason)
    obs = review.snapshot(game)
    pick = record["actions"][step]
    mask = obs["mask"].copy()
    why, choices = guard.restrict(obs, pick)
    assert why == reason and choices.any() and not choices[pick]
    assert (choices <= mask).all()
    np.testing.assert_array_equal(mask, obs["mask"])
    if reason == "smoke":
        obs["paths"][0, guard.symbol] = game.schema.code("room_symbol", "ELITE")
        assert guard.restrict(obs, pick) is None
        obs["paths"][0, guard.symbol] = guard.emerald
    key = {"route": "emerald", "smoke": "emerald"}.get(reason, reason)
    obs["scalars"][guard.s[key + "_key"]] = 1
    assert guard.restrict(obs, pick) is None


@pytest.mark.parametrize(
    ("index", "step", "expected"),
    [
        (10946, 761, "Defend_R"),
        (10335, 117, "END_TURN"),
        (18870, 1121, "END_TURN"),
        (11144, 1273, "Anger>CorruptHeart"),
        (17503, 1120, "Blood for Blood+>CorruptHeart"),
    ],
)
def test_rescue_changes_the_public_choice_without_touching_the_live_game(
    losses, index, step, expected, monkeypatch
):
    record = losses[index]
    game = state_before(record, step)
    obs = review.snapshot(game)
    before = {k: v.copy() for k, v in obs.items()}
    roots = game.env.pool_roots

    def checked(env, slots, seeds, **kwargs):
        assert seeds is not None and len(seeds) == len(slots)
        return roots(slots, seeds, **kwargs)

    monkeypatch.setattr(type(game.env), "pool_roots", checked)
    policy = Rescue(game, lambda *_: record["actions"][step])
    action = policy(obs, policy.planner.combat)
    assert obs["mask"][action] and review.describe(obs, action) == expected
    assert not game.env.pool_live
    for k, v in review.snapshot(game).items():
        np.testing.assert_array_equal(v, before[k])
    obs["scalars"][policy.s["runic_dome"]] = 1
    assert policy(obs, policy.planner.combat) == record["actions"][step]


def test_pattern_is_certain_and_visible_or_ignored(losses):
    game = state_before(losses[17924], 967)
    planner = PatternSearch(game)
    obs = game.observe()
    known = planner.attacks(obs)
    assert known.sum() == 2
    obs["intents"][:, :, planner.fields["p"]][known] = 9999
    assert not planner.attacks(obs).any()
    obs["intents"][:, :, planner.fields["p"]][known] = 10000
    obs["scalars"][:, planner.s["runic_dome"]] = 1
    assert not planner.attacks(obs).any()


def test_same_fight_with_and_without_next_attack_cost(losses):
    result = review.review(losses[17924])
    arms = {b["name"]: b for b in result["branches"]}
    assert arms["pattern"]["start"] == arms["prior"]["start"]
    assert arms["pattern"]["won"] and not arms["prior"]["won"]
    assert arms["pattern"]["first"]["new"] == "FearPotion>SpireSpear"
    rec = review.review(losses[10335])
    turn = next(c for c in rec["changes"] if c["step"] == 117)
    assert turn["gain"] == -3 and not turn["advised"]


def test_replay_key_corrections_and_heart_counterfactuals(losses):
    keys = heart.read_records([FOLDER / "changed.jsonl"], MODEL, 2026)
    battles = heart.read_records([FOLDER / "hearts.jsonl"], MODEL, 2026)
    assert len(keys) == 21 and sum(r["heart_killed"] for r in keys) == 20
    assert len(battles) == 13 and all(r["heart_killed"] for r in battles)
    for r in keys + battles:
        old = losses[r["index"]]
        step = r["intervention"].get("step", r["intervention"].get("start"))
        assert old["actions"][:step] == r["actions"][:step]
        assert old["actions"] != r["actions"]
        assert heart.replay(r)["illegal_actions"] == 0
    with pytest.raises(ValueError, match="Mixed"):
        heart.read_records([FOLDER / "changed.jsonl", FOLDER / "hearts.jsonl"])
    assert next(r for r in battles if r["index"] == 18870)["actions"][1121] == END


@pytest.mark.parametrize("index", [10012, 12663, 13222, 14500, 16984])
def test_stall_or_unaffordable_event_exit(losses, index):
    r = losses[index]
    step = len(r["actions"]) - (2 if index == 14500 else 1)
    game = state_before(r, step)
    policy = Rescue(game, lambda *_: r["actions"][step])
    obs = review.snapshot(game)
    choice = policy(obs, obs["scalars"][policy.s["decision_kind"]])
    assert choice == (210 if index == 14500 else END)
    assert obs["mask"][choice] and not game.env.pool_live
    path = next(
        d for d in heart.read_records([FOLDER / "exceptions.jsonl"], MODEL) if d["index"] == index
    )
    assert path["actions"][: step + 1] == r["actions"][:step] + [choice]
    assert heart.replay(path)["heart_killed"]


def test_preserve_all_pairs_and_negative_counterexamples():
    with (FOLDER / "keys.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["index"]) for r in rows] == list(range(10000, 20000))
    assert sum(bool(r["reason"]) for r in rows) == 21
    assert sum(int(r["old_heart"]) for r in rows) == 9241
    assert sum(int(r["new_heart"]) for r in rows) == 9261
    assert all(r["new_heart"] >= r["old_heart"] for r in rows)
    with (FOLDER / "trial.csv").open() as f:
        trial = list(csv.DictReader(f))
    with (FOLDER / "defense.csv").open() as f:
        defend = list(csv.DictReader(f))
    assert len(defend) == 341
    assert sum(r["defend"] > r["keys"] for r in defend) == 3
    assert sum(r["defend"] < r["keys"] for r in defend) == 4
    assert len(trial) == 294
    assert sum(r["rescue"] < r["original"] for r in trial) == 3
    assert sum(r["rescue"] > r["original"] for r in trial) == 16


def test_fifty_distinct_original_misses_have_a_complete_winning_replay(losses):
    wins = set()
    for file in (
        "changed.jsonl",
        "hearts.jsonl",
        "exceptions.jsonl",
        "trial-changes.jsonl",
        "defense-changes.jsonl",
    ):
        for r in heart.read_records([FOLDER / file], MODEL, 2026, character="ironclad"):
            result = heart.replay(r)
            if result["heart_killed"]:
                assert r["game_seed"] == losses[r["index"]]["game_seed"]
                wins.add(r["index"])
    assert len(wins) == 50
