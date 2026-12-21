"""Strict comparison of a recorded win with live play across CPU kernels."""

import numpy as np
import torch

from stsbot.a20 import heart
from stsbot.a20.environment import Runs
from stsbot.a20.student import LAYOUT
from stsbot.a20.tactics import SOURCE, VERB


def assert_identical_play(actual, record):
    if actual["actions"] == record["actions"]:
        return
    # CPU kernels can break a tie between two identical cards differently.
    # Require identical observations (including hashes) and terminal result.
    assert heart.replay(actual) == heart.replay(record)
    games = [Runs(1, record["seed"], [record["game_seed"]], record["character"]) for _ in range(2)]
    pos = games[0].schema.col("cards", "pos")
    for a, b in zip(actual["actions"], record["actions"], strict=True):
        if a != b:
            assert VERB[a] == VERB[b] and VERB[a] in ("PLAY", "SELECT_CARD")
            assert LAYOUT["tgt_row"][a] == LAYOUT["tgt_row"][b]
            obs = games[0].observe()
            i, j = SOURCE[a], SOURCE[b]
            cards = np.delete(obs["cards"][0], pos, axis=1)
            np.testing.assert_array_equal(cards[i], cards[j])
            np.testing.assert_array_equal(obs["cards_b"][0, i], obs["cards_b"][0, j])
            x = heart.encoder(obs)
            # Identical inputs can differ by a few float32 ULPs in different
            # rows of a batched matrix multiply. Check the inputs exactly.
            for features in (x.moves, x.ids):
                torch.testing.assert_close(
                    features[x.actions == a], features[x.actions == b], rtol=0, atol=0
                )
            logits = heart.model(x)[0].detach()
            torch.testing.assert_close(logits[x.actions == a], logits[x.actions == b])
        left = games[0].step([a])
        right = games[1].step([b])
        for key in games[0].schema.obs_tables:
            assert np.array_equal(left[key], right[key]), key
