"""Search training and play must respect the observation boundary and seed split."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sts_env import eval_seed, train_seed, vocab_names

from stsbot.a20 import apprentice, heart
from stsbot.a20.benchmark import paired
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs
from stsbot.a20.evaluate import play
from stsbot.a20.student import Encoder, Student
from stsbot.a20.tactics import CARDS, PRIORITY, VERB, Tactics
from stsbot.a20.turn import TurnSearch

MODELS = Path(__file__).resolve().parents[1] / "models/a20"


def action(verb):
    return int(np.flatnonzero(VERB == verb)[0])


def test_retained_block_is_per_enemy_and_per_branch():
    games = Runs(4, 74, character="defect")
    obs = games.observe()
    planner = TurnSearch(games)
    obs["powers"][:] = 0
    obs["monsters"][:] = 0
    obs["monsters"][:, :2, planner.block_col] = [12, 40]
    barricade = planner.powers["Barricade"]
    # Player Barricade and ordinary enemy block do not count.
    obs["powers"][0, 0, :3] = [0, barricade, -1]
    obs["powers"][1, 0, :3] = [2, barricade, -1]
    obs["powers"][2, 0, :3] = [1, barricade, -1]
    obs["powers"][2, 1, :3] = [2, barricade, -1]
    assert planner._retained_block(obs).tolist() == [0, 40, 52, 0]


def test_open_only_a_legal_card_offer_before_leaving():
    game = Runs(4, 29, character="defect")
    obs = game.observe()
    rules = Tactics(game.schema, "defect")
    obs["scalars"][:, rules.s["decision_kind"]] = game.schema.code("decision_kind", "COMBAT_REWARD")
    obs["mask"][:] = 0
    offer = action("CHOOSE_OPTION")
    leave = action("CONFIRM")
    obs["mask"][:, leave] = 1
    obs["mask"][[0, 1, 3], offer] = 1
    obs["options"][:, 0, :2] = [rules.reward, rules.card_reward]
    obs["options"][1, 0, 1] = vocab_names()["reward_type"].index("GOLD") + 1
    picks = np.full(4, leave)
    rules.apply(obs, picks, None, None, [True, True, True, False])
    assert picks.tolist() == [offer, leave, leave, leave]


@pytest.mark.parametrize("char", ["silent", "watcher"])
def test_do_not_delay_a_potion_against_lethal_or_an_elite(char):
    game = Runs(3, 29, character=char)
    obs = game.observe()
    rules = Tactics(game.schema, char)
    s = rules.s
    state = obs["scalars"]
    state[:, s["decision_kind"]] = game.schema.code("decision_kind", "COMBAT_TURN")
    state[:, s["hp"]] = 10
    state[:, s["block"]] = 2
    state[:, s["incoming_max"]] = [11, 12, 5]
    state[:, s["room_kind"]] = game.schema.code("room_symbol", "MONSTER")
    state[2, s["room_kind"]] = game.schema.code("room_symbol", "ELITE")
    obs["mask"][:] = 0
    potion = action("USE_POTION")
    card = action("PLAY")
    obs["mask"][:, [0, card, potion]] = 1
    picks = np.full(3, potion)
    choices = Encoder(game.schema, char)(obs)
    rules.apply(obs, picks, torch.tensor([[0.0, 1.0, 2.0]]).expand(3, -1), choices, np.ones(3))
    assert picks.tolist() == [card, potion, potion]


@pytest.mark.parametrize("char", SEARCH_CHARACTERS)
def test_turn_search_uses_new_worlds_and_never_changes_live_games(char, monkeypatch):
    assert set(PRIORITY[char]) <= set(CARDS)
    game = Runs(3, 74, character=char)
    control = Runs(3, 74, character=char)
    search = TurnSearch(game)
    original = game.env.pool_roots
    seen = []

    def roots(env, indices, seeds, **kwargs):
        assert seeds is not None and len(seeds) == len(indices)
        seen.append(len(seeds))
        return original(indices, seeds, **kwargs)

    monkeypatch.setattr(type(game.env), "pool_roots", roots)
    for _ in range(15):
        mask = game.observe()["mask"]
        plan = search.plan(np.array([True, True, False]))
        assert game.env.pool_live == 0 and plan[-1] == -1
        moves = np.where(plan >= 0, plan, mask.argmax(1))
        assert mask[np.arange(3), moves].all()
        game.step(moves)
        control.step(moves)
        for key, value in game.observe().items():
            np.testing.assert_array_equal(value, control.observe()[key])
    assert seen


def test_search_replay_training_and_bad_data(tmp_path):
    char = "defect"
    model = Student.load(MODELS / char / "student.npz", char)
    seeds = [int(train_seed(9, 0, i)) for i in range(2)]
    with pytest.raises(ValueError, match="evaluation seed"):
        apprentice.demonstrate(model, [int(eval_seed(9, 0))])
    records = apprentice.demonstrate(model, seeds)
    with pytest.raises(ValueError, match="Duplicate"):
        apprentice.examples(records, char, {seeds[0]})
    with pytest.raises(ValueError, match="Invalid search replay"):
        apprentice.examples([dict(records[0], outcome="bogus")], char, set())
    (tmp_path / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="incompatible"):
        apprentice.train_search(tmp_path, char, 5, 2, 1, 1, 1, reuse=True)
    apprentice.train_search(tmp_path, char, 9, 2, 1, 1, 1, reuse=True)
    learner = Student.load(tmp_path / "ppo.npz", char)
    assert learner.tactical and learner.dims[1] > model.dims[1]
    assert play(learner, 23, 1, 0, True)[0]["strategy"] == "rules"


@pytest.mark.parametrize("char", SEARCH_CHARACTERS)
def test_shipped_tactical_heads_work_with_raw_replays_and_optional_search(char):
    path = MODELS / char / "tactical.npz"
    model = Student.load(path, char)
    assert model.tactical
    heart._init(None, path, char)
    record = heart.run(41, 0, heart.select, char)
    raw = play(model, 41, 1, 0, False)[0]
    assert heart.replay(record)["floor"] == raw["floor"]
    planned = play(model, 41, 1, 0, True, "search")[0]
    recorded = heart._play((41, 0, char, "search"))
    assert recorded["strategy"] == "search"
    replayed = heart.replay(recorded)
    assert all(replayed[k] == planned[k] for k in ("hp", "floor", "act", "decisions", "outcome"))
    assert planned["illegal_actions"] == 0


def test_paired_act2_counts_and_seed_guard():
    a = [{"character": "defect", "seed": 1, "index": i, "game_seed": i, "act": 1} for i in range(6)]
    b = [dict(r, act=2) for r in a]
    assert paired(a, b) == (6, 0, 0.03125)
    with pytest.raises(ValueError, match="Unpaired"):
        paired(a, b[::-1])


@pytest.mark.parametrize("char", SEARCH_CHARACTERS)
@pytest.mark.parametrize("file", ["example.jsonl", "search-example.jsonl"])
def test_shipped_act2_evidence_replays_with_the_matching_model(char, file):
    directory = MODELS.parents[1] / "experiments/characters" / char
    records = heart.read_records(
        [directory / file], model=MODELS / char / "tactical.npz", character=char
    )
    assert len(records) == 1
    result = heart.replay(records[0])
    assert result["act"] >= 2 and result["illegal_actions"] == 0


def test_cannot_combine_assisted_and_raw_runs():
    folder = MODELS.parents[1] / "experiments/characters/defect"
    with pytest.raises(ValueError, match="Mixed or unknown strategies"):
        heart.read_records([folder / "example.jsonl", folder / "search-example.jsonl"])


def test_collect_chest_relic_or_last_key_in_expedition():
    game = Runs(4, 21, character="silent")
    rules = Tactics(game.schema, "silent", expedition=True)
    obs = game.observe()
    state = obs["scalars"]
    state[:, rules.s["decision_kind"]] = game.schema.code("decision_kind", "COMBAT_REWARD")
    state[:, rules.s["act"]] = [1, 2, 3, 3]
    state[3, rules.s["sapphire_key"]] = 1
    leave = action("CONFIRM")
    relic = action("CHOOSE_OPTION")
    key = relic + 1
    obs["mask"][:] = 0
    obs["mask"][:, [relic, key, leave]] = 1
    for i, name in enumerate(("RELIC", "SAPPHIRE_KEY")):
        obs["options"][:, i, :2] = [rules.reward, vocab_names()["reward_type"].index(name) + 1]
    moves = np.full(4, leave)
    rules.apply(obs, moves, None, None, [True] * 4)
    assert moves.tolist() == [relic, relic, key, relic]


@pytest.mark.parametrize("char", SEARCH_CHARACTERS)
def test_expedition_reaches_act_three(char):
    folder = MODELS.parents[1] / "experiments/characters/expedition"
    (r,) = heart.read_records(
        [folder / f"{char}.jsonl"], MODELS / char / "tactical.npz", 2026, character=char
    )
    assert r["strategy"] == "expedition"
    assert heart.replay(r)["act"] == 3
