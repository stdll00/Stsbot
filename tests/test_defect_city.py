import gzip
import json
from collections import Counter
from copy import deepcopy

import pytest

from scripts.defect_city import batches, validate, weights
from scripts.defect_credit import fit
from scripts.report_defect_deck import first_changes
from scripts.train_defect_summit import collect
from stsbot.a20 import defect_deck
from stsbot.a20.defect_act1 import DefectAct1
from stsbot.a20.defect_city import features, recommend
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, RELICS, SOURCE


def sample(name):
    with gzip.open(f"experiments/defect-city/{name}.jsonl.gz", "rt") as f:
        return [json.loads(next(f)) for _ in range(2)]


def test_city_branches_are_complete_matching_train_offers_through_the_last_boss():
    parents, trials = sample("parents"), sample("trials")
    groups = validate(parents, trials)
    assert len(groups) == 2
    assert set(groups[0]["design"]) == {121, 240}
    assert fit(groups)["pairs"]["Echo Form"] == [0, 0, 1]
    assert fit(groups)["pairs"]["Rainbow"] == [0, 1, 0]
    # All moves in the first offer win. No within-offer preference is identifiable.
    assert set(weights(groups[:1]).values()) == {0.0}
    damaged = deepcopy(trials)
    damaged[1]["branches"].pop()
    with pytest.raises(ValueError, match="skip"):
        validate(parents, damaged)
    damaged = deepcopy(trials)
    damaged[1]["step"] += 1
    with pytest.raises(ValueError, match="prefix"):
        validate(parents, damaged)
    trials[0]["branches"][0]["clear"] = False
    with pytest.raises(ValueError, match="outcome"):
        validate(parents, trials)
    with pytest.raises(ValueError, match="training"):
        batches(parents + parents)
    parents[1]["game_seed"] += 1
    with pytest.raises(ValueError, match="training"):
        batches(parents)


def test_summit_data_tracks_the_same_parent_for_all_its_branches():
    groups = validate(sample("parents"), sample("trials"))
    states, labels = collect(groups)
    assert len(states) == len(labels)
    seeds, won, hp = labels.T
    assert set(seeds) == {g["game_seed"] for g in groups}
    assert won[seeds == groups[0]["game_seed"]].all()
    assert set(won[seeds == groups[1]["game_seed"]]) == {0, 1}
    assert (hp[won == 0] == 0).all()
    assert (hp[won == 1] > 0).all()


def test_first_change_identifies_the_intervention_and_detects_unrelated_differences():
    parent, trial = sample("parents")[1], sample("trials")[1]
    prefix = parent["actions"][: trial["step"]]

    def child(branch):
        return dict(
            parent, actions=prefix + [branch["action"]] + branch["actions"], clear=branch["clear"]
        )

    left, right = [child(b) for b in trial["branches"][::2]]
    assert first_changes([left], [right]) == {"City / Rainbow": [1, 0, 0]}
    assert first_changes([left], [left]) == {}
    with pytest.raises(ValueError, match="A0 Act 3 boss"):
        first_changes([left], [right], summit=True)
    with pytest.raises(ValueError, match="Truncated"):
        first_changes([left], [dict(left, actions=prefix)])
    with pytest.raises(ValueError, match="Unpaired"):
        first_changes([left], [dict(right, game_seed=0)])
    i = trial["step"] - 1
    wrong = dict(right, actions=prefix[:i] + [prefix[i] + 1])
    with pytest.raises(ValueError, match="Unexpected first change"):
        first_changes([left], [wrong])


def test_card_value_depends_on_orbs_duplicates_and_skip_margin():
    deck = Counter(["Defragment", "Glacier", "Chill", "Buffer"])
    design = features({121: "Buffer", 122: "Core Surge", 240: "SKIP"}, 121, deck, 4)
    assert "duplicate/Buffer" in design[121]
    assert "orbs/Core Surge" in design[122]
    assert "energy" not in design[240]
    assert recommend(design, 121, {"card/Core Surge": 0.04}) == 121
    assert recommend(design, 121, {"orbs/Core Surge": 0.08}) == 122
    assert recommend(design, 121, {"orbs/SKIP": 0.08}) == 240
    deck["Chill"] = 0
    changed = features({121: "Buffer", 122: "Core Surge", 240: "SKIP"}, 121, deck, 4)
    assert recommend(changed, 121, {"orbs/Core Surge": 0.08}) == 121


def make_screen():
    game = Runs(1, 0, character="defect", ascension=0)
    policy = DefectAct1(game)
    obs = game.observe()
    state, s = obs["scalars"][0], policy.rules.s
    state[s["deck_size"]] = 1
    obs["cards"][:] = 0
    obs["cards"][0, -1, :4] = [CARDS.index("Strike_B"), policy.builder.deck, 0, 1]
    obs["mask"][:] = 0
    obs["mask"][0, 240] = 1
    return policy, obs, state, s


def test_city_reward_only_overrides_eligible_card_decisions(monkeypatch):
    policy, obs, state, s = make_screen()
    monkeypatch.setattr(defect_deck, "learned_weights", lambda: {"card/Machine Learning": 0.2})
    state[s["act"]] = 2
    state[s["floor"]] = 33
    state[s["decision_kind"]] = policy.builder.reward
    obs["mask"][0, 121:123] = 1
    obs["cards"][0, SOURCE[121], 0] = CARDS.index("Echo Form")
    obs["cards"][0, SOURCE[122], 0] = CARDS.index("Machine Learning")

    def pick(prior=121):
        return policy.builder.choose(obs, 0, prior)

    assert pick() == 122
    obs["mask"][0, 207] = 1
    assert pick(207) == 207
    obs["mask"][0, 240] = 0
    assert pick() == 121
    obs["mask"][0, 240] = 1
    for field, value in (("act", 3), ("floor", 34), ("ascension", 20), ("deck_size", 2)):
        original = state[s[field]]
        state[s[field]] = value
        assert pick() == 121
        state[s[field]] = original
    policy.use_beyond_policy()
    assert pick() == 121


def test_a20_boss_rewards_require_the_experimental_model_and_a_real_skip(monkeypatch):
    policy, obs, state, s = make_screen()
    state[s["act"]] = 2
    state[s["floor"]] = 33
    state[s["ascension"]] = 20
    state[s["decision_kind"]] = policy.builder.reward
    obs["mask"][0, 121] = 1
    obs["cards"][0, SOURCE[121], 0] = CARDS.index("Machine Learning")
    monkeypatch.setattr(defect_deck, "endgame_weights", lambda: {"card/Machine Learning": 1})
    assert policy.builder.choose(obs, 0, 240) == 240
    policy.builder.heart_draft = True
    assert policy.builder.choose(obs, 0, 240) == 121
    obs["mask"][0, 207] = 1
    assert policy.builder.choose(obs, 0, 207) == 207
    state[s["floor"]] = 34
    assert policy.builder.choose(obs, 0, 240) == 240
    state[s["floor"]] = 33
    policy.use_pre_heart_policy()
    assert policy.builder.choose(obs, 0, 240) == 240


def test_beyond_shop_uses_legal_relic_or_removal_even_without_affordable_cards():
    policy, obs, state, s = make_screen()
    state[s["act"]] = 3
    state[s["decision_kind"]] = policy.builder.shop
    code = policy.games.schema.code
    obs["mask"][0, 207:209] = 1
    obs["options"][0, SOURCE[207], :2] = [code("option_kind", "SHOP_PURGE"), 0]
    obs["options"][0, SOURCE[208], :2] = [
        code("option_kind", "SHOP_RELIC"),
        RELICS.index("DataDisk"),
    ]

    def pick():
        return policy.builder.choose(obs, 0, 240)

    assert pick() == 208
    obs["mask"][0, 121] = 1
    obs["cards"][0, SOURCE[121], 0] = CARDS.index("Defragment")
    assert pick() == 121
    obs["mask"][0, 121] = 0
    obs["mask"][0, 208] = 0
    assert pick() == 207
    obs["cards"][0, -1, 0] = CARDS.index("Defragment")
    assert pick() == 240
    obs["cards"][0, -1, 0] = CARDS.index("Strike_B")
    state[s["act"]] = 2
    assert pick() == 240
    state[s["act"]] = 3
    state[s["ascension"]] = 20
    assert pick() == 240
    policy.builder.shop_ascension = 20
    assert pick() == 207
    policy.use_beyond_policy()
    assert pick() == 240
