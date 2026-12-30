import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.silent_copilot import blocked_by_key
from scripts.silent_copilot_policy import MODEL, Policy
from stsbot.a20.environment import Runs


def position(step):
    """Recreate a public decision without querying its eventual outcome."""
    path = Path("experiments/characters/ascent/silent.jsonl")
    row = json.loads(path.read_text(encoding="utf8").splitlines()[0])
    game = Runs(1, 2026, [row["game_seed"]], "silent", ascension=row["ascension"])
    for move in row["actions"][:step]:
        assert not game.step([move])["terminated"][0]
    return game


def test_raw_scores_include_options_hidden_by_the_embedded_card_guide():
    game = position(40)
    policy = Policy(game)
    batch = game.observe()
    assert policy.encode(batch).actions.shape == (1, 1)
    move, scores = policy.suggest()
    with torch.inference_mode():
        x = policy.raw(batch)
        raw = policy.actor(x)[0][0].double().softmax(0)
    assert move in scores
    assert set(scores) == {121, 122, 123, 240}
    assert sum(scores.values()) == pytest.approx(1)
    assert scores == pytest.approx(dict(zip(x.actions[0].tolist(), raw.tolist())))


def test_rescue_is_deterministic_and_keeps_the_live_observation():
    game = position(532)
    policy = Policy(game)
    before = {k: v[0].copy() for k, v in game.observe().items()}
    assert policy.rescue.eligible(before)
    move, scores = policy.suggest()
    assert before["mask"][move]
    assert policy.suggest() == (move, scores)
    for key, current in game.observe().items():
        np.testing.assert_array_equal(current[0], before[key])


def test_last_emerald_route_overrides_unsafe_raw_preference(monkeypatch):
    game = position(668)
    policy = Policy(game)
    obs = {k: v[0] for k, v in game.observe().items()}
    assert policy.rule.guard.restrict(obs, 207)[0] == "route"
    assert blocked_by_key(obs, game.schema) == {207: "route"}
    original = policy._scores

    def prefer_unsafe(view):
        if view["mask"][207]:
            return torch.tensor([207, 208]), torch.tensor([5.0, 0.0])
        return original(view)

    monkeypatch.setattr(policy, "_scores", prefer_unsafe)
    move, scores = policy.suggest()
    assert scores[207] > scores[208]
    assert move == 208


def test_ascension_and_policy_identity():
    game = Runs(1, 123, character="silent", ascension=17)
    policy = Policy(game, rescue=False)
    assert policy.rule.ascension == 17
    assert policy.rescue is None
    assert sha256(MODEL.read_bytes()).hexdigest() in policy.model_id
    assert "wave7" in policy.model_id
    assert Policy(game).model_id != policy.model_id
    assert policy.suggest() == (207, {207: 1.0})


def test_reject_non_silent_or_multiple_slots():
    for game in (Runs(1, 123, character="defect"), Runs(2, 123, character="silent")):
        with pytest.raises(ValueError, match="one Silent"):
            Policy(game)
