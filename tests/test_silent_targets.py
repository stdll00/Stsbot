import gzip
import json
from collections import Counter
from itertools import islice

import pytest
from sts_env import replay_episodes, train_seed

from scripts.silent_ascent import Choices
from scripts.silent_reward_credit import labels
from scripts.silent_target_search import tally
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_lethal import POWER, TARGET
from stsbot.a20.silent_targets import SilentBossTargets
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def test_search_comparison_requires_a_common_prefix_and_prior():
    old = {"moves": [41, 12, 3], "edits": [], "won": 0}
    new = {"moves": [41, 13], "edits": [[1, 12, 13]], "won": 1}
    counts = Counter()
    tally(counts, old, new)
    tally(counts, old, old)
    assert counts["fights"] == 2
    assert counts["gain"] == counts["changed"] == counts["edits"] == 1
    for change in (
        {"moves": [40, 13]},
        {"edits": []},
        {"edits": [[1, 14, 13]]},
        {"edits": [[1, 12, 14]]},
        {"edits": [[3, 12, 13]]},
    ):
        with pytest.raises(ValueError, match="diverged"):
            tally(counts, old, {**new, **change})
    with pytest.raises(ValueError, match="control"):
        tally(counts, new, old)


@pytest.fixture
def target(request):
    # Exact action prefixes from the published training archive.
    i, step = request.param
    with gzip.open("experiments/silent-wave/offers/wave4-681289-1024.jsonl.gz", "rt") as f:
        row = json.loads(next(islice(f, i, None)))
    game = Runs(1, 0, character="silent", ascension=0)
    seed = int(row["game_seed"])
    assert seed == train_seed(681289, i, 0)
    prefix = row["actions"][:step]
    states, _ = replay_episodes(
        config_for("silent", ascension=0), [seed], prefix, [0, step], [step - 1], num_threads=1
    )
    game.env.load_episode(0, states[0])
    assert not game.step([prefix[-1]])["terminated"][0]
    return game, row["actions"][step]


@pytest.mark.parametrize("target", [(1, 569)], indirect=True)
def test_only_the_requested_ladder_level_can_change_a_target(target):
    game, original = target
    schema = game.schema
    view = {k: v[0].copy() for k, v in game.observe().items()}
    default = Choices(schema, "wave7")
    climbing = Choices(schema, "wave7", ascension=1)
    assert default.choose(view, original) == 2
    assert climbing.choose(view, original) == original
    view["scalars"][schema.col("scalars", "ascension")] = 1
    assert default.choose(view, original) == original
    assert climbing.choose(view, original) == 2
    assert climbing.reserve.ascension == 1
    assert climbing.policies[schema.code("decision_kind", "MAP")].ascension == 1
    with pytest.raises(ValueError, match="restricted"):
        Choices(schema, "wave5", ascension=1)


@pytest.mark.parametrize("target,expected", [((1, 569), 2), ((2, 428), 23)], indirect=["target"])
def test_changes_only_the_target_of_a_legal_card_in_the_second_boss_fight(target, expected):
    game, original = target
    batch = game.observe()
    view = {k: v[0] for k, v in batch.items()}
    base, policy = (Choices(game.schema, x) for x in ("wave4", "wave5"))
    assert not base.eligible(batch)[0] and policy.eligible(batch)[0]
    assert base.choose(view, original) == original
    after = policy.choose(view, original)
    assert after == expected and after != original and view["mask"][after]
    assert VERB[after] == VERB[original] == "PLAY" and SOURCE[after] == SOURCE[original]
    assert TARGET[after] != TARGET[original]
    change = labels("target", None, batch, original, after)
    assert change["card"] == CARDS[view["cards"][SOURCE[after], 0]]
    assert change["to"] in ("TorchHead", "BronzeOrb")
    assert change["old_target"] != change["new_target"]
    with pytest.raises(ValueError, match="same card"):
        labels("target", None, batch, after, after)
    rule = SilentBossTargets(game.schema)
    assert rule.choose(view, after) == after
    for key in ("runic_dome", "obs_overflow", "ascension", "free_kill_plays_0"):
        scalars = view["scalars"].copy()
        scalars[rule.s[key]] = 1
        assert rule.choose(dict(view, scalars=scalars), original) == original
    mask = view["mask"].copy()
    mask[after] = 0
    assert rule.choose(dict(view, mask=mask), original) == original
    cards = view["cards"].copy()
    cards[SOURCE[original], 0] = CARDS.index("Neutralize")
    assert rule.choose(dict(view, cards=cards), original) == original
    view["monsters"][TARGET[original], rule.hp] = 17
    assert rule.choose(view, original) == original


@pytest.mark.parametrize("target", [(1, 569)], indirect=True)
def test_do_not_chase_the_last_torch_or_an_enemy_already_dying_from_poison(target):
    game, original = target
    view = {k: v[0] for k, v in game.observe().items()}
    rule = SilentBossTargets(game.schema)
    row = view["monsters"][0]
    row[rule.hp] = 2
    row[rule.armor] = 25
    assert rule.choose(view, original) == original
    row[rule.hp] = 0
    assert rule.choose(view, original) == original


@pytest.mark.parametrize("target", [(2, 428)], indirect=True)
def test_preserves_automaton_target_until_an_orb_holds_a_card(target):
    game, original = target
    view = {k: v[0] for k, v in game.observe().items()}
    rule = SilentBossTargets(game.schema)
    powers = view["powers"]
    powers[powers[:, 1] == POWER.index("Stasis")] = 0
    assert rule.choose(view, original) == original
