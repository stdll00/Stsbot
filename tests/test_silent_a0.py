import gzip
import json
import sys
from itertools import islice

import numpy as np
import pytest
from sts_env import replay_episodes

from scripts import silent_ascent, silent_ascent_eval
from scripts.silent_ascent import Choices
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_a0 import BASE, OPENING, pick_reward
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def offer(*names, floor=20, deck=None):
    return {
        "floor": floor,
        "names": [*names, ""],
        "counts": deck or {},
        "choices": list(range(1, len(names) + 2)),
        "up": [0] * (len(names) + 1),
    }


def test_damage_window_ends_at_three_sources_or_first_boss():
    row = offer("Dagger Spray", "Blur", floor=5, deck={"Strike_G": 5, "Deadly Poison": 2})
    assert pick_reward(row, 1) == 2
    row["names"][0] = "Bouncing Flask"
    assert pick_reward(row, 2) == 1
    row["counts"]["Dash"] = 1
    assert pick_reward(row, 1) == 2
    row.update(counts={}, floor=16)
    assert pick_reward(row, 1) == 2
    assert pick_reward(offer("Flying Knee", "Slice", floor=5), 2) == 1
    assert pick_reward(offer("Flying Knee", "Slice"), 1) == 3


def test_offers_use_poison_sources_duplicates_and_upgrades():
    row = offer("Catalyst", "Backflip")
    assert pick_reward(row, 1) == 2
    row["counts"]["Noxious Fumes"] = 1
    assert pick_reward(row, 2) == 1
    row["up"][1] = 1
    assert pick_reward(row, 2) == 2  # Same score, preserve the prior.
    assert pick_reward(row, 1) == 1
    assert pick_reward(row, 99) == 99
    assert pick_reward(offer("Corpse Explosion", deck={"Corpse Explosion": 1}), 1) == 2
    assert pick_reward(offer("Accuracy", deck={"Blade Dance": 2}), 2) == 1
    assert pick_reward(offer("Accuracy", deck={"Blade Dance": 1}), 1) == 2
    assert (BASE.keys() | OPENING.keys()) <= set(CARDS)


@pytest.mark.parametrize(
    ("archive", "baseline", "candidate", "parent", "step", "old_card", "new_card"),
    [
        ("wave-681286", "wave3", "wave4", 1, 391, "Infinite Blades", ""),
        ("wave-681286", "wave3", "wave4", 2, 715, "Dodge and Roll", "Well Laid Plans"),
        ("wave-681286", "wave3", "wave4", 3, 105, "", "Terror"),
        ("wave4-681289", "wave6", "wave7", 0, 17, "", "Caltrops"),
        ("wave4-681289", "wave6", "wave7", 0, 55, "Glass Knife", "Well Laid Plans"),
        ("wave4-681289", "wave6", "wave7", 3, 164, "Deflect", ""),
        ("wave4-681289", "wave6", "wave8", 0, 17, "", "Calculated Gamble"),
        ("wave4-681289", "wave6", "wave8", 1, 805, "Deadly Poison", ""),
        ("wave4-681289", "wave6", "wave8", 5, 61, "Dagger Throw", "Well Laid Plans"),
    ],
)
def test_can_skip_switch_or_take_on_real_offers(
    archive, baseline, candidate, parent, step, old_card, new_card
):
    root = silent_ascent.OFFER_SCORES
    with gzip.open(root / f"{archive}-1024.jsonl.gz", "rt") as data:
        row = json.loads(next(islice(data, parent, parent + 1)))
    actions = row["actions"]
    episode = replay_episodes(
        config_for("silent", ascension=0),
        [int(row["game_seed"])],
        actions,
        [0, len(actions)],
        [step],
        num_threads=1,
    )[0][0]
    schema = Runs(1, 0, character="silent", ascension=0).schema
    obs = {k: v[0].copy() for k, v in episode.observation().items()}
    before, after = Choices(schema, baseline), Choices(schema, candidate)
    old = actions[step]
    assert before.choose(obs, old) == old

    def card(move):
        return "" if VERB[move] == "SKIP" else CARDS[obs["cards"][SOURCE[move], 0]]

    assert card(old) == old_card
    assert card(after.choose(obs, old)) == new_card
    for floor in (16, 33):
        obs["scalars"][schema.col("scalars", "floor")] = floor
        assert after.choose(obs, old) == before.choose(obs, old)


def test_shop_prefers_removal_after_first_fights_and_protects_final_deck():
    game = Runs(1, 0, character="silent", ascension=0)
    obs = {k: v[0].copy() for k, v in game.observe().items()}
    schema = game.schema
    policy = Choices(schema, "a0")
    shop = schema.code("decision_kind", "SHOP")
    craft = policy.policies[shop]
    state = obs["scalars"]
    state[policy.kind] = shop
    cards = obs["cards"]
    cards.fill(0)
    buy, second = np.flatnonzero(VERB == "SELECT_CARD")[:2]
    purge = np.flatnonzero(VERB == "CHOOSE_OPTION")[0]
    skip = np.flatnonzero(VERB == "SKIP")[0]
    obs["mask"][:] = 0
    obs["mask"][[buy, purge, skip]] = 1
    obs["options"][SOURCE[purge], 0] = craft.purge
    cards[SOURCE[buy], 0] = CARDS.index("Flying Knee")
    cards[SOURCE[second], :2] = CARDS.index("Strike_G"), craft.deck
    state[craft.s["floor"]] = 5
    assert policy.choose(obs, buy) == buy
    state[craft.s["floor"]] = 6
    assert policy.choose(obs, skip) == purge
    obs["mask"][purge] = 0
    assert policy.choose(obs, buy) == skip
    cards[SOURCE[buy], 0] = CARDS.index("Footwork")
    assert policy.choose(obs, skip) == buy
    state[craft.s["floor"]] = 53
    state[policy.kind] = craft.select
    state[craft.s["select_purpose"]] = schema.code("select_purpose", "REMOVE")
    obs["mask"][:] = 0
    obs["mask"][[buy, second]] = 1
    assert policy.choose(obs, buy) == second
    assert Choices(schema, "rest_draft_craft").choose(obs, buy) == buy
    state[craft.s["obs_overflow"]] = 1
    assert policy.choose(obs, buy) == buy
    state[craft.s["obs_overflow"]] = 0
    state[craft.s["ascension"]] = 20
    assert policy.choose(obs, buy) == buy


def test_one_seed_uses_a0_without_a_profile(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["silent_ascent", "--game", "123"])
    monkeypatch.setattr(
        silent_ascent, "screen", lambda args, profile: calls.append((profile, args.games))
    )
    silent_ascent.main()
    assert calls == [("a0", 1)]


@pytest.mark.parametrize("args", [["a0", "--ladder"], ["a0_craft"], ["a0_spear_draft"]])
def test_browser_rejects_incompatible_presets(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["silent_ascent_eval", *args])
    with pytest.raises(SystemExit) as exc:
        silent_ascent_eval.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("variant", "seed", "count"),
    [("fast-a0", 761992, 512), ("climb-a0_spear", 681205, 256)],
)
def test_recorded_heart_win_and_public_choices_replay(variant, seed, count):
    from scripts.silent_a0_report import ARCHIVES
    from scripts.silent_ascent_report import replay
    from scripts.silent_credit_eval import panel

    rows = panel(ARCHIVES, variant, 0, seed, count, None)
    example = next(row for row in rows if row["heart_killed"])
    schema = Runs(1, 0, character="silent", ascension=0).schema
    stats = replay([example], Choices(schema, "a0"))
    assert stats["interventions"]["CARD_REWARD"] > 0
    assert sum(stats["interventions"].values()) == len(example["interventions"]["moves"])


def test_paired_evaluation_and_independent_sample():
    from scripts.silent_a0_report import FAST, SEARCH, summary

    results = summary()
    original, new = (results["fast_total"][arm] for arm in FAST)
    assert original["n"] == new["n"] == 1024
    for key, measures in new["metrics"].items():
        assert measures["count"] == (
            original["metrics"][key]["count"] + measures["gain"] - measures["loss"]
        )
    assert new["metrics"]["clear"]["count"] > original["metrics"]["clear"]["count"]
    assert new["metrics"]["kill"]["count"] > original["metrics"]["kill"]["count"]
    assert set(results["761994"][SEARCH]["metrics"]["clear"]) == {"count"}
