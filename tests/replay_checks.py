"""Strict comparison of a recorded win with live play across CPU kernels."""

import numpy as np
import torch

from stsbot.a20 import heart
from stsbot.a20.environment import Runs
from stsbot.a20.student import LAYOUT
from stsbot.a20.tactics import SOURCE, VERB


def _ordered_hand(obs, schema):
    """Align the hand without changing the live engine or any other pile."""
    cards = obs["cards"][0]
    hand = np.flatnonzero(cards[:, schema.col("cards", "loc")] == schema.code("loc", "HAND"))
    pos = schema.col("cards", "pos")
    assert np.array_equal(cards[hand, pos], hand)
    rows = np.column_stack((np.delete(cards[hand], pos, axis=1), obs["cards_b"][0, hand]))
    order = hand[np.lexsort(rows.T)]
    result = dict(obs)
    for key in ("cards", "cards_b"):
        result[key] = obs[key].copy()
        result[key][0, hand] = obs[key][0, order]
    result["cards"][0, hand, pos] = hand
    return result


def assert_identical_play(actual, record):
    if actual["actions"] == record["actions"]:
        return
    # CPU kernels can break a tie between two identical cards differently.
    # Require identical observations up to hand order, and the same terminal result.
    assert heart.replay(actual) == heart.replay(record)
    assert_same_cards(
        record["character"], record["game_seed"], actual["actions"], record["actions"]
    )


def assert_same_cards(character, game_seed, actions, recorded):
    """Allow another copy of the same card, and nothing else, in two plays of one game."""
    games = [Runs(1, 0, [game_seed], character) for _ in range(2)]
    pos = games[0].schema.col("cards", "pos")
    for a, b in zip(actions, recorded, strict=True):
        obs, other = (game.observe() for game in games)
        reordered = not np.array_equal(obs["cards"], other["cards"])
        if a != b or (reordered and VERB[a] in ("PLAY", "SELECT_CARD")):
            assert VERB[a] == VERB[b] and VERB[a] in ("PLAY", "SELECT_CARD")
            assert LAYOUT["tgt_row"][a] == LAYOUT["tgt_row"][b]
            i, j = SOURCE[a], SOURCE[b]
            np.testing.assert_array_equal(
                np.delete(obs["cards"][0, i], pos), np.delete(other["cards"][0, j], pos)
            )
            np.testing.assert_array_equal(obs["cards_b"][0, i], other["cards_b"][0, j])
            x, y = heart.encoder(obs), heart.encoder(other)
            # Identical inputs can differ by a few float32 ULPs in different
            # rows of a batched matrix multiply. Check the inputs exactly.
            for f, g in ((x.moves, y.moves), (x.ids, y.ids)):
                torch.testing.assert_close(f[x.actions == a], g[y.actions == b], rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(
                    heart.model(x)[0][x.actions == a], heart.model(y)[0][y.actions == b]
                )
        left = games[0].step([a])
        right = games[1].step([b])
        if not np.array_equal(left["cards"], right["cards"]):
            assert reordered or a != b
            # Hashes cover whole tables in their original order. Compare both
            # card tables directly after alignment and all other hashes as-is.
            changed = [
                games[0].schema.obs_tables.index(k)
                for k in ("cards", "cards_b")
                if not np.array_equal(left[k], right[k])
            ]
            left = _ordered_hand(left, games[0].schema)
            right = _ordered_hand(right, games[1].schema)
            for obs in (left, right):
                obs["hashes"] = np.delete(obs["hashes"], changed, axis=1)
        for key in games[0].schema.obs_tables:
            assert np.array_equal(left[key], right[key]), key
