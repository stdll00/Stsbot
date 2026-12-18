"""Pairs share a training seed but never straddle the validation boundary."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from replay_checks import assert_identical_play
from sts_env import eval_seed, train_seed

from stsbot.a20 import heart
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import SmallPolicy, play
from stsbot.a20.paired_train import SYNERGY, choose_games, refine, train
from stsbot.a20.student import Student
from stsbot.a20.tactics import CARDS, SOURCE


def _sample(teacher, idx):
    return {
        "character": "silent",
        "seed": int(train_seed(7, 0, idx)),
        "teacher": teacher,
        "decisions": 1,
        "actions": [207],
        "ascension": 20,
        "start_floor": 0,
        "illegal_actions": 0,
        "act": 2,
        "floor": 30,
        "outcome": "DEATH",
        "heart_killed": 0,
    }


def test_select_one_teacher_per_seed_and_keep_ties():
    first = [_sample("specialist", i) for i in range(3)]
    second = [_sample("ascent", i) for i in range(3)]
    second[1]["floor"] = 31
    first[2].update(act=3, floor=52, outcome="VICTORY")
    second[2].update(act=4, floor=57, outcome="VICTORY", heart_killed=1)
    assert choose_games(first, second, "silent", 7, 3) == [first[0], second[1], second[2]]
    with pytest.raises(ValueError, match="Incomplete"):
        choose_games(first, second[:-1], "silent", 7, 3)


@pytest.mark.parametrize(
    "bad",
    [
        {"seed": int(eval_seed(7, 0))},
        {"seed": int(train_seed(7, 0, 1))},
        {"teacher": "specialist"},
        {"illegal_actions": 1},
        {"start_floor": 10},
        {"character": "watcher"},
        {"heart_killed": 1, "act": 3, "outcome": "VICTORY"},
    ],
)
def test_reject_incompatible_pair_even_if_it_would_lose(bad):
    a = _sample("specialist", 0)
    b = _sample("ascent", 0)
    b.update(bad)
    with pytest.raises(ValueError):
        choose_games([a], [b], "silent", 7, 1)


def test_finetune_from_paired_replays_and_reuse(tmp_path):
    stats = train(tmp_path, "silent", 95, 3, 1, 1)
    first = Student.load(tmp_path / "epoch-1.npz", "silent")
    assert stats["training_steps"] > 0 and stats["validation_steps"] > 0
    assert len(stats["history"]) == 2
    repeated = train(tmp_path, "silent", 95, 3, 1, 1, reuse=True)
    assert stats == repeated
    second = Student.load(tmp_path / "epoch-1.npz", "silent")
    assert all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    records = [json.loads(s) for s in (tmp_path / "ascent.jsonl").read_text().splitlines()]
    assert all(g["teacher"] == "ascent" for g in records)
    with pytest.raises(ValueError, match="fresh seed"):
        refine(tmp_path, "silent", 95, 3, 1, 1)
    refined = refine(tmp_path, "silent", 96, 3, 1, 1)
    assert refined["seed"] == 96 and refined["episodes"] == 3
    assert refined["training_steps"] and refined["validation_steps"]
    with pytest.raises(ValueError, match="incompatible adaptive"):
        refine(tmp_path, "silent", 97, 3, 1, 1, reuse=True)


@pytest.mark.parametrize("char", SEARCH_CHARACTERS)
def test_adaptive_batch_matches_fresh_neow_and_replay(char):
    assert set(SYNERGY[char]) <= set(CARDS)
    model = Path("models/a20") / char / "paired.npz"
    batch = play(Student.load(model, char), 2026, 2, 62000, True, "adaptive")
    heart._init(None, model, char)
    record = heart._play((2026, 62001, char, "adaptive"))
    assert record["strategy"] == "adaptive"
    replayed = heart.replay(record)
    for key in ("hp", "decisions", "act", "floor", "outcome"):
        assert batch[1][key] == replayed[key]


@pytest.mark.parametrize("char", SEARCH_CHARACTERS)
def test_adaptive_routes_each_slot_to_its_current_act(monkeypatch, char):
    games = Runs(4, 71, character=char)
    weights = Student.load(Path("models/a20") / char / "paired.npz", char)
    player = SmallPolicy(games, weights, "adaptive")
    assert player.search.hp_cost_scale == (1.0 if char == "defect" else 2.0)
    assert player.endgame[1].hp_cost_scale == 1.0
    assert player.search.adaptive and player.endgame[1].adaptive
    obs = games.observe()
    obs["scalars"][:, player.rules.s["act"]] = [1, 2, 3, 4]
    active = torch.tensor([True, False, True, True]).numpy()
    before = []

    def capture(obs, actions, logits, choices, slots):
        before.append(slots.tolist())

    monkeypatch.setattr(player.rules, "apply", capture)
    monkeypatch.setattr(player.endgame[0], "apply", capture)
    player.actions(active)
    assert before == [[True, False, False, False], [False, False, True, True]]


def test_adaptive_finishes_turn_on_conclude_against_reptomancer():
    # The old policy passed with enough energy to kill a dagger for free.
    record = json.loads(Path("experiments/characters/adaptive/watcher.jsonl").read_text())
    game = Runs(1, record["seed"], [record["game_seed"]], "watcher")
    for action in record["actions"][:451]:
        game.step([action])
    assert record["actions"][451] == 0
    model = Student.load(Path("models/a20/watcher/paired.npz"), "watcher")
    player = SmallPolicy(game, model, "adaptive")
    actions, _ = player.actions(np.array([True]))
    obs = game.observe()
    assert CARDS[obs["cards"][0, SOURCE[actions[0]], 0]] == "Conclude"
    turn = player.rules.s["turn"]
    result = game.step(actions)
    assert result["scalars"][0, turn] == obs["scalars"][0, turn] + 1
    assert result["events"][0, player.search.e["turns_ended"]] == 0
    assert result["events"][0, player.search.e["kills"]] == 1
    assert result["events"][0, player.search.e["hp_lost"]] == 0


def test_adaptive_breaks_the_spheric_guardian_block_loop():
    model = Path("models/a20/defect/paired.npz")
    directory = Path("experiments/characters/adaptive")
    before, after = [
        heart.read_records([directory / f"defect-{label}.jsonl"], model, seed=2032)
        for label in ("stalled", "unstalled")
    ]
    assert len(before) == 6
    for lost, improved in zip(before, after, strict=True):
        assert lost["game_seed"] == improved["game_seed"]
        assert heart.replay(lost)["outcome"] in {"STALLED", "TURN_CAP"}
        assert heart.replay(improved)["floor"] > lost["floor"]

    # The old search passed with full HP, even though Beam Cell was free.
    record = before[0]
    game = Runs(1, record["seed"], [record["game_seed"]], "defect")
    for action in record["actions"][:317]:
        game.step([action])
    assert record["actions"][317] == 0
    player = SmallPolicy(game, Student.load(model, "defect"), "adaptive")
    planner = player.endgame[1]
    assert planner._retained_block(game.observe())[0] == 35
    for _ in range(planner.depth):
        actions, _ = player.actions(np.array([True]))
        result = game.step(actions)
        assert result["scalars"][0, planner.s["turn"]] == 8
        if planner._retained_block(result)[0] < 35:
            # No HP damage appears in the engine's reward for this attack.
            assert result["events"][0, planner.e["dmg_dealt"]] == 0
            break
    else:
        pytest.fail("Did not attack the Guardian's persistent block")


def test_silent_finishes_the_last_gremlin_in_two_turns():
    model = Path("models/a20/silent/paired.npz")
    path = Path("experiments/characters/adaptive/silent-stalled.jsonl")
    (record,) = heart.read_records([path], model, seed=2032)
    assert heart.replay(record)["outcome"] == "TURN_CAP"
    game = Runs(1, record["seed"], [record["game_seed"]], "silent")
    for action in record["actions"][:133]:
        game.step([action])
    player = SmallPolicy(game, Student.load(model, "silent"), "adaptive")
    s = player.search.s
    for _ in range(2 * player.search.depth):
        state = game.observe()["scalars"][0]
        assert state[s["turn"]] in (15, 16) and state[s["hp"]] == 8
        actions, _ = player.actions(np.array([True]))
        result = game.step(actions)
        if result["events"][0, player.search.e["combat_won"]]:
            break
    else:
        pytest.fail("Stuck defending against a lone Mad Gremlin")


def test_adaptive_defect_wins_without_a_boss_swap_or_a_recorded_policy():
    from stsbot.a20.route import NEOW
    from stsbot.a20.tactics import RELICS

    model = Path("models/a20/defect/paired.npz")
    path = Path("experiments/characters/adaptive/defect-win.jsonl")
    (record,) = heart.read_records([path], model, seed=2033, start=187, episodes=1)
    result = heart.replay(record)
    assert result["ascension"] == 20 and result["start_floor"] == 0
    assert result["keys"] == 3 and result["last_encounter"] == "The Heart"
    assert result["heart_killed"] == 1 and result["outcome"] == "VICTORY"
    assert result["hp"] == 14 and result["illegal_actions"] == 0

    heart._init(None, model, "defect")
    actual = heart._play((2033, 187, "defect", "adaptive"))
    assert_identical_play(actual, record)
    game = Runs(1, 2033, [actual["game_seed"]], "defect")
    game.step(actual["actions"][:1])
    offer = game.observe()["options"][0, SOURCE[actual["actions"][1]], 1]
    assert NEOW[offer] == "TEN_PERCENT_HP_BONUS"
    for action in actual["actions"][1:-1]:
        game.step([action])
    assert RELICS.index("Pandora's Box") not in game.observe()["relics"][0, :, 0]
