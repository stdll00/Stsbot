"""Check each discovery game from Neow by live play and by independent replay."""

from pathlib import Path

import pytest
from replay_checks import assert_identical_play

from stsbot.a20 import heart
from stsbot.a20.characters import SEARCH_CHARACTERS

ROOT = Path(__file__).resolve().parents[1]


def test_watcher_tied_copies_keep_the_same_play_across_hand_positions():
    model = ROOT / "models/a20/watcher/specialist.npz"
    path = ROOT / "experiments/characters/ascent/watcher.jsonl"
    (record,) = heart.read_records([path], model, seed=2026, character="watcher")
    heart._init(None, model, "watcher")
    # Play the other copy of Mental Fortress first, with Vault between the copies.
    actions = record["actions"].copy()
    assert actions[888:891] == [22, 23, 8]
    actions[888:891] = [8, 23, 15]
    assert_identical_play(dict(record, actions=actions), record)


@pytest.mark.parametrize("character", SEARCH_CHARACTERS)
def test_ascent_wins_from_neow_without_recorded_actions(character):
    example = ROOT / "experiments/characters/ascent" / f"{character}.jsonl"
    model = ROOT / "models/a20" / character / "specialist.npz"
    (record,) = heart.read_records([example], model, seed=2026, character=character)
    assert record["strategy"] == "ascent"

    # Replay catches an invalid trace even if a newly trained policy could win it.
    replayed = heart.replay(record)
    assert replayed["ascension"] == 20 and replayed["start_floor"] == 0
    assert replayed["heart_killed"] == 1 and replayed["keys"] == 3
    assert replayed["last_encounter"] == "The Heart"
    assert replayed["illegal_actions"] == 0 and replayed["hp"] > 0

    # Supply no trace or intermediate state to the player.
    heart._init(None, model, character)
    actual = heart._play((record["seed"], record["index"], character, "ascent"))
    assert actual["heart_killed"] == 1 and actual["outcome"] == "VICTORY"
    assert_identical_play(actual, record)


@pytest.mark.parametrize("character", SEARCH_CHARACTERS)
def test_pandora_screen_reproduces_initial_decks_across_batches(character):
    from stsbot.a20.openings import pandora_decks

    # Cover reusing the env, then a final partial batch.
    sample = list(pandora_decks(character, 2027, 31, 270))
    assert sample and len(dict(sample)) == len(sample)
    for index, deck in sample:
        assert 31 <= index < 301
        assert "AscendersBane" in deck
        assert not any(name.startswith(("Defend_", "Strike_")) for name in deck)
    assert sample == list(pandora_decks(character, 2027, 31, 105)) + list(
        pandora_decks(character, 2027, 136, 165)
    )


def test_opening_sample_requires_enough_decks_and_distinct_indices(tmp_path):
    from stsbot.a20.evaluate import play_indices
    from stsbot.a20.openings import evaluate_openings

    with pytest.raises(ValueError, match="Only 1 Pandora"):
        evaluate_openings("silent", 2027, [(12, ["Catalyst"])], 2, tmp_path / "a.csv")
    with pytest.raises(ValueError, match="duplicate evaluation"):
        play_indices(None, 2027, [4, 4], True, "ascent")
