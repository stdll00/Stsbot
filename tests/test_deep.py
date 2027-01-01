import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sts_env import eval_seed

from scripts import deep_battles
from scripts.deep_battles import compare, report
from stsbot.a20 import deep, heart
from stsbot.a20.deep import Budget, DeepBattles, FightScore, GauntletScore
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.packed import PackedGreedy
from stsbot.a20.student import Student

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models/a20"


def fight(character, seeds=(3,), strategy="deep"):
    """Advance several A20 starts to the first enemy turn choice."""
    games = Runs(len(seeds), 0, [int(eval_seed(515, i)) for i in seeds], character)
    model = Student.load(MODELS / character / "keyed.npz", character)
    policy = SmallPolicy(games, model, strategy)
    turn = games.schema.col("scalars", "turn")
    outside = SmallPolicy(games, model, "keys")
    for _ in range(40):
        obs = games.observe()
        waiting = obs["scalars"][:, turn] > 0
        if waiting.all():
            return games, policy
        moves = outside.actions(~waiting)[0]
        # Slots already in a fight pass until the others arrive.
        moves[waiting] = 0
        games.step(moves)
    pytest.fail("no fight reached")


@pytest.mark.parametrize(
    ("character", "name"),
    [
        ("defect", "keyed"),
        ("watcher", "keyed"),
        ("silent", "keyed"),
        ("defect", "paired"),
    ],
)
def test_packed_scores_pick_the_same_moves_as_the_student(character, name):
    games = Runs(24, 9, character=character)
    model = Student.load(MODELS / character / f"{name}.npz", character)
    encode, greedy = model.encoder(games.schema), PackedGreedy(model)
    assert greedy.supported is (name == "keyed")
    floor = games.schema.col("scalars", "floor")

    @torch.no_grad()
    def check(x):
        scores = model(x)[0]
        picked = scores.gather(1, greedy(x)[:, None]).squeeze(1)
        # Copies of one card tie, and rounding may favor either.
        torch.testing.assert_close(picked, scores.amax(1), rtol=0, atol=1e-4)
        return scores.argmax(1)

    for step in range(120):
        obs = games.observe()
        x = encode(obs)
        if step % 4 == 0:
            # Cover the late actor, and batches that mix both actors.
            mixed = {k: v.copy() for k, v in obs.items()}
            mixed["scalars"][:: 1 + step % 3, floor] = 50
            check(encode(mixed))
        picks = check(x)
        games.step(x.engine_actions(picks))


def test_search_is_off_unless_requested(monkeypatch):
    def fail(*_):
        raise AssertionError("deep search was built")

    monkeypatch.setattr(deep.DeepBattles, "__init__", fail)
    for character, strategies in (
        ("defect", ("none", "keys", "adaptive", "defect-act1")),
        ("watcher", ("none", "keys", "adaptive")),
    ):
        games = Runs(1, 0, [int(eval_seed(515, 0))], character)
        model = Student.load(MODELS / character / "keyed.npz", character)
        for strategy in strategies:
            assert SmallPolicy(games, model, strategy).deep is None
        with pytest.raises(AssertionError, match="was built"):
            SmallPolicy(games, model, "deep")


@pytest.mark.parametrize("character", ["defect", "watcher"])
def test_choices_are_legal_repeatable_and_keep_the_live_run(character):
    games, policy = fight(character, (0, 1, 2))
    before = {k: v.copy() for k, v in games.observe().items()}
    active = np.ones(3, dtype=bool)
    first = policy.actions(active)[0]
    assert before["mask"][np.arange(3), first].all()
    for name, table in before.items():
        np.testing.assert_array_equal(games.observe()[name], table)
    assert games.env.pool_live == 0
    np.testing.assert_array_equal(policy.actions(active)[0], first)
    # A run gets the same move alone and next to other runs.
    for i in range(3):
        alone = policy.actions(np.arange(3) == i)[0]
        assert alone[i] == first[i]


@pytest.mark.parametrize("character", ["defect", "watcher"])
def test_futures_do_not_depend_on_the_hidden_draw_order(character):
    """Two slots with the same public state but other seeds get the same worlds."""
    games, policy = fight(character)
    search = policy.deep
    obs = games.observe()
    (options,) = [np.flatnonzero(obs["mask"][0])[:3]]
    calls = []
    real = games.env.pool_roots
    search.games = type("Games", (), {})()
    search.games.env = type(
        "Env",
        (),
        {
            "__getattr__": lambda _, name: getattr(games.env, name),
            "pool_roots": lambda _, slots, seeds, strict: (
                calls.append(seeds.copy()) or real(slots, seeds, strict=strict)
            ),
        },
    )()
    worlds = np.arange(4)
    (values,) = search._futures(obs, np.array([0]), [options], worlds)
    assert values.shape == (len(options), 4) and np.isfinite(values).all()
    turn = obs["scalars"][0, search.s["turn"]]
    assert calls[0].tolist() == [9707533 + 104729 * int(turn) + 7919 * w for w in range(4)]
    assert not set(calls[0].tolist()) & {int(s) for s in games.env.episode_seeds()}


@pytest.mark.parametrize("character", ["defect", "watcher"])
def test_remembered_replies_are_what_the_student_says(character, monkeypatch):
    """Each state is asked once. The answer and the reduced set of tables are the full ones."""
    games, policy = fight(character, (3, 4))
    search = policy.deep
    asked, replies = [], search._replies

    def check(states, out, rows):
        found = replies(states, out, rows)
        x = search.encode({k: out[k][rows] for k in games.schema.obs_tables})
        scores = policy.model(x)[0]
        slots = x.actions.numpy() == found[:, None]
        assert slots.any(1).all()
        picked = scores[torch.from_numpy(slots)]
        torch.testing.assert_close(picked, scores.amax(1), rtol=0, atol=1e-4)
        asked.append((len(states), sum(s in search.before for s in states)))
        return found

    monkeypatch.setattr(search, "_replies", check)
    for _ in range(2):
        games.step(policy.actions(np.ones(2, bool))[0])
    assert sum(known for _, known in asked) > 0


def test_the_policy_move_stays_without_a_clear_gain():
    policy = fight("defect")[1]
    pick = policy.deep._pick
    prior = np.zeros(8)
    assert pick(prior[None]) == 0
    assert pick(np.stack((prior, prior + 0.004))) == 0  # below the margin
    assert pick(np.stack((prior, prior + 0.1, prior + 0.2))) == 2
    noisy = np.array([1.0, -0.9] * 4)
    assert pick(np.stack((prior, noisy))) == 0  # within one standard error
    # A steady small gain wins only when ranked by its lower bound.
    lucky = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    values = np.stack((prior, lucky, prior + 0.3))
    assert pick(values) == 1
    policy.deep.budget = Budget((8,), (8,), cautious=True)
    assert pick(values) == 2


def test_late_worlds_are_used_from_the_first_act_3_boss_on(monkeypatch):
    games, policy = fight("watcher", seeds=(3, 4, 5, 6))
    obs = {k: v.copy() for k, v in games.observe().items()}
    obs["scalars"][:, games.schema.col("scalars", "floor")] = (3, 33, 50, 56)
    search = policy.deep
    seen = {}

    def note(_obs, slots, _options, worlds, _chosen):
        seen.update(dict.fromkeys(map(int, slots), worlds))

    monkeypatch.setattr(search, "_decide", note)
    monkeypatch.setattr(search, "_options", lambda *_: np.array([0, 1]))
    active, chosen = np.ones(4, bool), np.zeros(4, np.int64)
    for late, expected in ((None, (8, 16)), ((32, 64), (32, 64))):
        search.budget = Budget((4, 8), (8, 16), late_worlds=late)
        search.apply(obs, active, chosen, None, None)
        assert seen == {0: (4, 8), 1: (8, 16), 2: expected, 3: expected}


def test_second_round_compares_the_best_moves_and_the_policy():
    games, policy = fight("watcher")
    search = policy.deep
    seen = []

    def futures(_obs, slots, options, worlds):
        seen.append(([o.tolist() for o in options], worlds.tolist()))
        # Later options are better, so the first ones drop out.
        return [np.repeat(np.arange(len(o))[:, None] / 10.0, len(worlds), 1) for o in options]

    search._futures = futures
    chosen = np.array([7])
    options = np.array([7, 1, 2, 3, 4])
    search._decide(games.observe(), np.array([0]), [options], (4, 8), chosen)
    assert seen == [
        ([[7, 1, 2, 3, 4]], [0, 1, 2, 3]),
        ([[7, 2, 3, 4]], list(range(1000, 1008))),
    ]
    assert chosen[0] == 4


def rows(schema, n):
    return {
        **schema.alloc_rows(n, ("scalars", "monsters", "potions")),
        "events": np.zeros((n, len(schema["events"].columns)), np.int32),
        **{k: np.zeros(n, np.uint8) for k in ("terminated", "truncated", "error_code")},
    }


def test_fight_value_prefers_winning_then_hp_then_potions():
    schema = Runs(1, 0, character="defect").schema
    score = FightScore(schema)
    out = rows(schema, 5)
    s, e = score.s, score.e
    out["scalars"][:, s["hp"]] = [40, 80, 80, 0, 30]
    out["events"][[0, 1, 2], e["combat_won"]] = 1
    out["events"][2, e["potions_used"]] = 1
    out["terminated"][3] = 1
    score.start(out["scalars"], out["monsters"])
    done, value = score(np.arange(5), out)
    assert done.tolist() == [True, True, True, True, False]
    np.testing.assert_allclose(value[:4], [1.175, 1.35, 1.25, 0])
    state = out["scalars"].copy()
    state[:, s["room_kind"]] = score.boss
    score.start(state, out["monsters"])
    assert score(np.arange(5), out)[1][2] == pytest.approx(1.33)


def test_gauntlet_continues_to_the_second_boss_and_the_heart():
    schema = Runs(1, 0, character="watcher").schema
    score = GauntletScore(schema)
    start = rows(schema, 6)
    s, e = score.s, score.e
    start["scalars"][:, s["floor"]] = [33, 50, 50, 55, 55, 56]
    start["monsters"][:, 0, score.monster_hp] = 100
    score.start(start["scalars"], start["monsters"])
    out = rows(schema, 6)
    out["scalars"][:, s["floor"]] = [33, 50, 51, 55, 56, 56]
    out["scalars"][:, s["hp"]] = 40
    out["scalars"][:, s["max_hp"]] = 80
    out["events"][:, e["combat_won"]] = 1
    done, value = score(np.arange(6), out)
    # Beating only the first of two fights is not the end.
    assert done.tolist() == [True, False, True, False, True, True]
    np.testing.assert_allclose(value[done], [1.125, 1.125, 1.025, 1.025])
    # Dying in the second fight is worth more than dying in the first.
    out["events"][:] = 0
    out["terminated"][:] = 1
    done, value = score(np.arange(6), out)
    assert done.all() and value[2] == 0.25 and value[1] == 0 and value[4] == 0.15


def test_large_batches_are_split_without_dropping_decisions():
    parts = deep._split([1500, 600, 600, 5000, 10])
    assert parts == [[0], [1, 2], [3], [4]]
    assert deep._split([]) == []


def test_deep_run_replays_from_its_actions(tmp_path):
    path = MODELS / "watcher/keyed.npz"
    heart._init(None, path, "watcher")
    # This short run ends in Act 1.
    record = heart._play((770032, 24, "watcher", "deep"))
    assert record["strategy"] == "deep" and record["floor"] == 12
    record["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = tmp_path / "run.jsonl"
    saved.write_text(json.dumps(record))
    heart.verify([saved], None, path, character="watcher")


def test_recorded_watcher_heart_kills_replay_without_a_model():
    records = heart.read_records(
        [ROOT / "experiments/deep-battles/watcher-wins.jsonl"],
        MODELS / "watcher/keyed.npz",
        character="watcher",
    )
    assert [r["index"] for r in records] == [339, 434, 893]
    for record in records:
        result = heart.replay(record)
        assert result["heart_killed"] == 1 and result["keys"] == 3
        assert result["illegal_actions"] == 0 and result["last_encounter"] == "The Heart"


@pytest.mark.parametrize("character", ["silent", "ironclad"])
def test_other_characters_are_rejected(character):
    games = Runs(1, 0, character=character)
    with pytest.raises(ValueError, match="not available"):
        DeepBattles(games, None)
    done = subprocess.run(
        [sys.executable, "-m", "stsbot.a20", "heart", "--character", character]
        + ["--strategy", "deep"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 2 and "deep requires" in done.stderr


def test_report_counts_gains_and_losses_on_the_same_starts():
    def side(floors, kills=()):
        return {
            i: {"game_seed": 100 + i, "floor": f, "heart_killed": int(i in kills)}
            for i, f in enumerate(floors)
        }

    before, after = side([16, 33, 50, 56]), side([34, 33, 33, 57], kills=(3,))
    table = {row[0]: row[1:5] for row in compare(before, after)}
    assert table["第1幕突破"] == (3, 4, 1, 0)
    assert table["第3幕ボス到達"] == (2, 1, 0, 1)
    assert table["心臓撃破"] == (0, 1, 1, 0)
    assert "4ラン" in report(before, after)
    after[0]["game_seed"] = 1
    with pytest.raises(ValueError, match="seed"):
        compare(before, after)
    del after[0]
    with pytest.raises(ValueError, match="different starts"):
        compare(before, after)


def test_games_in_a_folder_go_on_where_they_stopped(tmp_path, monkeypatch):
    played = []

    def play(task):
        played.append(task[3][0])
        return [{"index": i} for i in task[3]]

    monkeypatch.setattr(deep_battles, "play", play)
    tasks = [("defect", "deep", 1, range(k, k + 4)) for k in (0, 4, 8)]
    deep_battles.play_into(tmp_path, tasks[1])
    for task in tasks:
        deep_battles.play_into(tmp_path, task)
    assert played == [4, 0, 8]
    assert sorted(deep_battles.read(tmp_path)) == list(range(12))
    (tmp_path / "STOP").touch()
    assert deep_battles.play_into(tmp_path, ("defect", "deep", 1, range(12, 16))) == []
    assert not (tmp_path / "000012.jsonl").exists()
