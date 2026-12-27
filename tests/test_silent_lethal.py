import numpy as np
import pytest

from scripts.ascension_replay import LIVE
from scripts.ascension_search import controls
from stsbot.a20.environment import Runs
from stsbot.a20.silent_lethal import POWER, _candidates, _damage, make_lethal
from stsbot.a20.tactics import CARDS, SOURCE


@pytest.fixture
def collector():
    row = controls(LIVE / "silent-a0.jsonl.gz", "silent", 0)[49]
    game = Runs(1, 2026, [int(row["game_seed"])], "silent", ascension=0)
    for action in row["actions"][:-1]:
        game.step([action])
    obs = {k: v[0] for k, v in game.observe().items()}
    return game, obs, row["actions"][-1]


def test_last_collector_play_includes_poison_and_preserves_live_state(collector):
    game, obs, prior = collector
    assert CARDS[obs["cards"][SOURCE[prior], 0]] == "Strike_G"
    before = {k: v.copy() for k, v in obs.items()}
    choose = make_lethal(game)
    move = choose(obs, prior)
    assert obs["mask"][move]
    assert CARDS[obs["cards"][SOURCE[move], 0]] == "Dagger Spray"
    assert choose(obs, move) == move
    assert game.env.pool_live == 0
    for name, table in game.observe().items():
        np.testing.assert_array_equal(table[0], before[name])
    result = game.step([move])
    assert result["events"][0, game.schema.col("events", "boss_won")] == 1
    assert result["scalars"][0, game.schema.col("scalars", "hp")] == 1


@pytest.mark.parametrize("block, total", [(0, 49), (1, 48), (4, 43), (5, 42), (8, 37), (20, 37)])
def test_poison_bypasses_block_but_envenom_requires_an_unblocked_hit(block, total):
    assert _damage(4, 2, block, 37, 1, 1) == total
    assert _damage(4, 2, block, 37, 0, 1) == 37 + max(0, 8 - block)


def test_avoid_false_finishes_in_a_group_or_against_artifact(collector):
    game, obs, _ = collector

    def moves():
        return list(
            _candidates(obs, np.flatnonzero(obs["mask"]), game.schema.col("cards", "magic"))
        )

    assert moves() == [1]
    monsters = obs["monsters"]
    monsters[0, game.schema.col("monsters", "minion")] = 0
    assert not moves()
    monsters[0, game.schema.col("monsters", "minion")] = 1
    monsters[2, game.schema.col("monsters", "block")] = 4
    assert not moves()
    monsters[2, game.schema.col("monsters", "block")] = 0
    obs["powers"][-1, :3] = [3, POWER.index("Artifact"), 1]
    assert not moves()


def test_player_block_and_hidden_intent_prevent_intervention(collector):
    game, obs, prior = collector
    choose = make_lethal(game)
    state = obs["scalars"]
    state[game.schema.col("scalars", "block")] = 44
    assert choose(obs, prior) == prior
    state[game.schema.col("scalars", "block")] = 0
    state[game.schema.col("scalars", "runic_dome")] = 1
    assert choose(obs, prior) == prior
    assert not game.env.pool_live


def test_keep_a_winning_end_turn_even_when_a_play_is_certified():
    row = controls(LIVE / "silent-a0.jsonl.gz", "silent", 0)[3]
    game = Runs(1, 2026, [int(row["game_seed"])], "silent", ascension=0)
    for action in row["actions"][:581]:
        game.step([action])
    obs = {k: v[0] for k, v in game.observe().items()}
    state = obs["scalars"]
    assert state[game.schema.col("scalars", "free_kill_plays_0")]
    assert (
        state[game.schema.col("scalars", "incoming_max")]
        > state[game.schema.col("scalars", "block")]
    )
    prior = row["actions"][581]
    assert prior == 0
    assert make_lethal(game)(obs, prior) == prior
    assert game.step([prior])["events"][0, game.schema.col("events", "combat_won")]


def test_random_target_and_illegal_plays_never_become_proofs(collector):
    game, obs, prior = collector
    legal = np.flatnonzero(obs["mask"])
    obs["cards"][SOURCE[1], 0] = CARDS.index("Bouncing Flask")
    assert not list(_candidates(obs, legal, game.schema.col("cards", "magic")))
    # A free-kill bit without a corresponding legal move is ineligible.
    obs["scalars"][game.schema.col("scalars", "free_kill_plays_0")] = 1
    obs["mask"][1] = 0
    assert make_lethal(game)(obs, prior) == prior


def test_a_roll_dependent_win_cannot_certify_a_finish(collector, monkeypatch):
    game, obs, prior = collector
    # Simulate an incidental random hit during a seemingly successful line.
    original = game.env.pool_tally

    def tally(slots):
        from sts_env.preview import TALLY

        result = original(slots)
        result[:, TALLY["random_hits"]] += slots != 0
        return result

    monkeypatch.setattr(game.env, "pool_tally", tally)
    assert make_lethal(game)(obs, prior) == prior
    assert not game.env.pool_live
