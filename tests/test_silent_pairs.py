import csv
import gzip
import json
from copy import deepcopy
from itertools import combinations, islice
from types import SimpleNamespace

import numpy as np
import pytest
from sts_env import eval_seed

from scripts import silent_pairs_boss
from scripts.silent_forecast import Run
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import (
    actions_for,
    eligible,
    grid,
    name,
    retry,
    select_offer,
    train_parent,
)
from scripts.silent_pairs_ablation import SOURCES, choose, fold, policies_for
from scripts.silent_pairs_fit import DATA, STAGES, aggregate, contrasts, fit, terminal
from scripts.silent_pairs_heart import summary as heart_summary
from scripts.silent_pairs_play import PublicRunner, explain, fingerprint, load_policy
from scripts.silent_pairs_probe import interventions, next_offer, outcomes, winning_edit
from scripts.silent_pairs_report import (
    check_changes,
    late_ending,
    reversal,
    sampled_viewer,
    search_summary,
    sensitivity,
)
from scripts.verify_silent_forecast import METRICS, compare
from scripts.verify_silent_pairs import Replay
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_pairs import alternative, context, gain, group, recommend


def offer():
    return {
        "names": ["Bane", "", "Footwork"],
        "up": [0, 0, 1],
        "choices": [101, 77, 102],
        "counts": {"Strike_G": 3},
        "floor": 22,
        "act": 2,
    }


def test_two_actions_are_always_the_prior_and_a_take_skip_contrast():
    row = offer()
    old = deepcopy(row)
    assert alternative(row, 101) == alternative(row, 102) == 77
    assert alternative(row, 77) == 102
    assert alternative(row, 100) is None  # a different reward, e.g. Singing Bowl
    assert alternative(None, 77) is None
    assert alternative(dict(row, names=["Bane", "Dash", "Footwork"]), 101) is None
    assert row == old


def test_reuse_single_changes_and_follow_the_next_offer_on_each_path():
    first = {
        "first": {"step": 1},
        "single": {"suffix": [7, 23, 24, 8]},
        "second": {"step": 4},
        "double": {"suffix": [9, 25]},
    }
    last = {"first": {"step": 2}, "single": {"suffix": [4]}}
    row = {"actions": [1, 2, 3], "branches": [first, last]}
    assert grid(row, 0) == ([row, last["single"]], [first["single"], first["double"]])
    assert actions_for(row, first, "single") == [1, 7, 23, 24, 8]
    assert actions_for(row, first, "double") == [1, 7, 23, 24, 9, 25]
    assert actions_for(row, last, "single") == [1, 2, 4]
    assert grid(row, 1) == ([row], [last["single"]])
    del first["second"], first["double"]
    assert grid(row, 0) == ([row, last["single"]], [first["single"]])


@pytest.mark.parametrize("split", ["eval", "game"])
def test_known_wins_and_evaluation_games_cannot_become_training_parents(split):
    with pytest.raises(ValueError, match="training parent"):
        train_parent({"index": 0, "split": split}, 0)


def test_real_seed_replays_shifted_offers_and_retains_skip_into_catalyst():
    (row,) = read(DATA / "example.jsonl.gz")
    assert row["split"] == "game" and not row["heart_killed"]
    replay = Replay()
    replay.search(row)
    assert replay.counts == {
        "parents": 1,
        "offers": 28,
        "trajectories": 55,
        "actions": 43519,
        "kills": 9,
    }
    roots = row["branches"]
    j = next(j for j, root in enumerate(roots) if root["first"]["step"] == 318)
    root = roots[j]
    assert root["first"]["floor"] == 27 and root["second"]["floor"] == 29
    assert name(root["first"], "prior") == "Backflip"
    assert name(root["first"], "other") == "SKIP"
    assert name(root["second"], "prior") == "Catalyst"
    assert [[r["floor"] for r in side] for side in grid(row, j)] == [[51, 33], [57, 56]]
    assert roots[j - 1]["second"]["floor"] == 29  # changed path bypasses floor 27
    roots[j - 1]["second"] = root["first"]
    with pytest.raises(ValueError, match="next offer"):
        replay.search(row)


def test_act_three_retry_preserves_the_first_two_edits_and_never_recurses():
    def case(file):
        return next(row for row in read(DATA / "search" / file) if row["index"] == 8896)

    start = case("retry-parents.jsonl.gz")
    later = case("retries.jsonl.gz")
    assert retry(start) == {k: v for k, v in later.items() if k != "branches"}
    assert later["original"] == "double"
    assert (later["initial"], later["after"]) == (23, 59)
    assert not eligible(later, {"floor": 33, "step": 200})
    assert not eligible(later, {"floor": 34, "step": 59})
    assert retry(later) is None
    replay = Replay()
    for row, step, expected in [
        (start, 23, [[16, 16], [33, 56]]),
        (later, 678, [[56, 55], [55, 57]]),
    ]:
        replay.search(row)
        roots = row["branches"]
        j = next(j for j, root in enumerate(roots) if root["first"]["step"] == step)
        a, b = roots[j + 1]["first"], roots[j]["second"]
        assert a["names"] == b["names"] and a["up"] == b["up"]
        assert a["step"] != b["step"]
        assert [[r["floor"] for r in side] for side in grid(row, j)] == expected
    assert replay.counts["kills"] == 1
    assert winning_edit(later)[1] == "double"
    assert retry(dict(start, floor=56)) is None


def end(floor):
    return {
        "floor": floor,
        "outcome": "VICTORY" if floor == 57 else "DEATH",
        "heart_killed": int(floor == 57),
    }


def test_labels_compare_the_best_followup_on_each_side_and_keep_losing_games():
    first = dict(offer(), prior=102, other=77)
    second = dict(offer(), prior=77, other=102)
    row = dict(
        end(33),
        branches=[
            {"first": first, "single": end(25), "second": second, "double": end(57)},
            {"first": second, "single": end(51)},
        ],
    )
    pairs = [(m, a[0], b[0]) for m, _, a, b in contrasts(row)]
    assert pairs == [
        ("single", 33, 25),
        ("paired", 51, 57),
        ("paired", 25, 57),
        ("single", 33, 51),
        ("paired", 33, 51),
    ]
    assert reversal(row, 0)
    assert not reversal(dict(row, floor=25), 0)  # ties are not preference reversals
    del row["branches"][0]["double"]
    with pytest.raises(ValueError, match="Incomplete second"):
        aggregate([row])


def test_ablation_uses_identical_training_examples_and_holds_out_both_offers():
    first = dict(offer(), step=25, prior=102, other=77)
    second = dict(offer(), step=44, prior=77, other=102)
    row = dict(
        end(33),
        branches=[{"first": first, "single": end(25), "second": second, "double": end(57)}],
    )
    split = aggregate([row] * 64, separate_second=True)
    policies = policies_for([None, split], 0)
    direct, look, extra, paired = policies.values()
    assert direct["support"] == look["support"] and direct["comparisons"] == 64
    assert extra["support"] == paired["support"] and extra["comparisons"] == 128
    assert paired == fit(aggregate([row] * 64), "paired", 1.0)
    assert choose(row, direct) == (33, -1, 0)
    assert choose(row, look) == (25, 25, 1)  # limited support on that path's second offer
    # Changing the held-out outcome does not change the chosen moves.
    row["branches"][0]["single"] = end(27)
    assert choose(row, look) == (27, 25, 1)


def test_policy_has_no_access_to_hidden_continuations_and_abstains_on_weak_evidence():
    visible = offer()
    first = dict(visible, prior=102, other=77)
    row = dict(end(25), branches=[{"first": first, "single": end(51)}])
    policy = fit(aggregate([row] * 64), "paired", 1)
    assert recommend(visible, 102, policy) == 77
    assert (
        recommend(dict(visible, game_seed="secret", second={}, heart_killed=1), 102, policy) == 77
    )
    assert recommend(visible, 77, policy) == 77  # no support in this direction
    key = context(visible, 102, 77)
    assert recommend(visible, 102, dict(policy, margin=gain(key, policy))) == 102
    assert recommend(visible, 102, dict(policy, support={group(key): 31})) == 102
    assert recommend(None, 102, policy) == 102
    row["branches"][0]["single"] = end(25)
    ties = fit(aggregate([row] * 64), "paired", 0)
    assert np.allclose(list(ties["weights"].values()), 0)
    assert recommend(visible, 102, ties) == 102
    with pytest.raises(ValueError, match="margin"):
        fit(aggregate([row]), "paired", float("nan"))


def test_two_changes_can_save_a_seed_but_multiple_winning_branches_are_not_multiple_games():
    first = dict(offer(), prior=102, other=77)
    second = dict(offer(), prior=77, other=102)
    winning = {"first": first, "single": end(25), "second": second, "double": end(57)}
    row = dict(end(33), branches=[winning, winning])
    winners = []
    summary = search_summary([row], winners)
    assert winners == [row]
    assert summary["search"]["double_wins"] == 2
    assert summary["best_per_seed"]["one_edit"]["heart_killed"] == 0
    assert summary["best_per_seed"]["up_to_two_edits"]["heart_killed"] == 1
    assert winning_edit(row) == (first, "double")
    winning["single"] = end(57)
    assert winning_edit(row) == (first, "single")


def test_public_evaluation_forks_only_after_a_real_disagreement():
    (row,) = read(DATA / "example.jsonl.gz")
    game = Runs(1, 2026, character="silent")
    view = RewardView(game.schema)
    pilot = SimpleNamespace(
        game=game, plan=SimpleNamespace(rewards=view), route=False, battle=False, edits={}
    )
    offer = next(r["first"] for r in row["branches"] if r["first"]["step"] == 318)
    prior, other = offer["prior"], offer["other"]
    key = context(offer, prior, other)
    skip = {"weights": {"Backflip": -2}, "support": {group(key): 32}, "minimum": 32, "margin": 1}
    policies = {"combined": None, "single": skip, "paired": skip}
    runner = PublicRunner(pilot, policies)
    run = Run((0, tuple(policies)), int(row["game_seed"]), row["actions"][:318])
    runner.slots[0] = run
    obs = run.snapshot().observation()
    moves = [prior]
    runner.pause(obs, moves)
    assert not runner.ready  # no student corrections in a simulated slot
    runner.real[0] = True
    runner.pause(obs, moves)
    assert moves == [prior] and run.index == (0, ("combined",))
    assert len(runner.ready) == 1
    episode, move, child = runner.ready[0]
    assert child.index == (0, ("single", "paired")) and move == other
    assert child.actions == run.actions and child.actions is not run.actions
    assert episode is not run.episode and child.snapshot() is episode
    assert runner.changes[0, "paired"] == runner.changes[0, "single"] == [[318, prior, other]]
    child.actions.append(move)
    assert len(run.actions) == 318
    with pytest.raises(ValueError, match="Unexplained"):
        check_changes(dict(row, changes=[], actions=child.actions), row, skip, None)


def test_resampling_cannot_choose_a_more_favorable_world_for_one_side():
    lost, at_heart, won = map(terminal, (end(27), end(56), end(57)))
    samples = [
        [[won, lost], [lost]],  # changing the first pick loses this win
        [[at_heart], [at_heart, won]],  # saved only by changing both
        [[lost], [lost]],
    ]
    actor, best = [row for row in outcomes({"draws": samples}) if row["target"] == "heart_killed"]
    assert actor["draws"] == best["draws"] == 3
    assert (actor["gained"], actor["lost"]) == (0, 1)
    assert (best["gained"], best["lost"]) == (1, 1)
    assert best["changed"] == best["original"] == 1


def test_select_a_manual_reward_without_using_wins_or_merging_same_floor_offers():
    row = {"branches": [{"first": {"floor": 20, "step": i}} for i in (42, 44)]}
    assert select_offer(row, step=44) == row["branches"][1]["first"]
    with pytest.raises(ValueError, match="2 offers.*--sample-step"):
        select_offer(row, floor=20)
    with pytest.raises(ValueError, match="0 offers"):
        select_offer(row, floor=21)
    with pytest.raises(ValueError, match="one reward"):
        select_offer(row, floor=20, step=44)
    assert next_offer({}) is None
    second = dict(offer(), prior=77, other=102)
    assert next_offer({"second": second}) == {
        "floor": 22,
        "cards": ["Bane", "Footwork+"],
        "prior": "SKIP",
        "other": "Footwork+",
    }


def test_manual_preview_keeps_both_actual_next_offers_in_each_draw():
    (example,) = read(DATA / "example.jsonl.gz")
    (record,) = read(DATA / "preview.jsonl.gz")
    first = select_offer(example, floor=24)
    assert record["step"] == first["step"] == 283
    assert record["prior"] == "Catalyst" and record["other"] == "SKIP"
    sample = sensitivity(record)
    assert sample["stage"] == 34 and sample["draws"] == 64
    assert sample["actor_34"] == [38, 41] and sample["actor_56"] == [3, 1]
    assert sample["actor_heart_killed"] == [0, 0]
    assert sample["worlds"][3][0]["offer"] is None
    assert [side["offer"]["floor"] for side in sample["worlds"][15]] == [29, 27]
    for offers, paths, world in zip(
        record["offers"], record["draws"], sample["worlds"], strict=True
    ):
        for offer_, endings, branch in zip(offers, paths, world, strict=True):
            assert branch["offer"] == offer_
            assert branch["floors"] == [r[0] for r in endings]
            if offer_:
                assert "SKIP" in (offer_["prior"], offer_["other"])
                assert {offer_["prior"], offer_["other"]} - {"SKIP"} <= set(offer_["cards"])
    broken = deepcopy(record)
    broken["offers"][0][0] = None
    with pytest.raises(ValueError, match="second decision"):
        sensitivity(broken)


def test_explanation_reconstructs_the_edited_offer_from_the_public_prefix():
    (row,) = read(DATA / "example.jsonl.gz")
    root = next(r for r in row["branches"] if r["first"]["step"] == 318)
    offer = root["first"]
    prior, other = offer["prior"], offer["other"]
    key = context(offer, prior, other)
    policy = {"weights": {"Backflip": -2}, "support": {group(key): 42}, "minimum": 32, "margin": 1}
    changed = dict(
        root["single"],
        index=row["index"],
        game_seed=row["game_seed"],
        actions=actions_for(row, root, "single"),
        changes=[[318, prior, other]],
    )
    assert explain(changed, policy)["changes"] == [
        {
            "step": 318,
            "floor": 27,
            "prior": "Backflip",
            "chosen": "SKIP",
            "predicted_points": 2,
            "comparisons": 42,
        }
    ]
    check_changes(changed, row, policy, None)
    with pytest.raises(ValueError, match="repeated correction"):
        check_changes(dict(changed, changes=changed["changes"] * 2), row, policy, None)
    with pytest.raises(ValueError, match="Different prefix"):
        check_changes(changed, dict(row, actions=row["actions"][:318]), policy, None)


def test_heart_probe_counts_shared_seeds_once_and_keeps_lost_wins():
    records = [
        {"index": 1, "win": 1, "after": 0},
        {"index": 1, "win": 0, "after": 1},
        {"index": 3, "win": 0, "after": 1},
        {"index": 7, "win": 1, "after": 0},
    ]
    report = heart_summary(records, True, 8, 1)
    assert report["starts"] == 8
    assert report["search"] == {
        "paths": 4,
        "seeds_at_heart": 3,
        "actor_wins": [1, 7],
        "search_wins": [1, 3],
        "gained": [3],
        "lost": [7],
    }
    live = [
        dict(records[0], kind="combined"),
        dict(records[1], kind="paired"),
        dict(records[2], kind="combined"),
    ]
    after = heart_summary(live, False, 8, 1)
    assert after["combined -> paired"] == {"gained": [1], "lost": [3], "p": 1.0}


def test_only_unselected_first_pass_comparisons_feed_the_public_policies():
    report = json.loads((DATA / "search" / "summary.json").read_text(encoding="utf8"))
    counts = report["search"]
    assert counts["trajectories"] == counts["starts"] + counts["offers"] + counts["second_offers"]
    assert counts["trajectories"] < counts["grid_leaves"]
    assert 0 < counts["changed_offer"] < counts["full_grids"]
    assert 0 < counts["reversed_same_offer"] <= counts["reversed_first"] < counts["full_grids"]
    assert report["retry"]["extra_trajectories"] > 0
    with pytest.raises(ValueError, match="training parent"):
        train_parent({"index": 0, "after": 23}, 0)
    totals = {"single": counts["offers"], "paired": counts["offers"] + counts["second_offers"]}
    stats = list(read(DATA / "contrasts.jsonl.gz"))
    for mode, n in totals.items():
        policy = load_policy(DATA, mode)
        assert policy["seed"] == report["train_seed"]
        assert policy["comparisons"] == n == sum(policy["support"].values())
        assert sum(v[0] for m, _, v in stats if m == mode) == n


def test_the_five_prior_wins_and_one_loss_replay_from_neow():
    path = DATA / "previous.jsonl.gz"
    rows = list(read(path))
    base = {r["game_seed"]: r for r in rows if r["variant"] == "combined"}
    assert len(base) == 6 and len(rows) == 18
    assert sum(r["heart_killed"] for r in base.values()) == 5
    replay = Replay()
    for row in rows:
        if row["variant"] == "combined":
            replay.play(row["game_seed"], row["actions"], row)
        else:
            policy = load_policy(DATA, row["variant"])
            assert row["policy"] == fingerprint(policy)
            check_changes(row, base[row["game_seed"]], policy, replay)
    losses = [(row["index"], offer["floor"]) for row, (offer, _) in interventions(path, True)]
    assert losses == [(5811, 24), (1665, 8), (14922, 5), (21, 45)]


def test_victory_room_with_two_keys_is_a_valid_loss_for_a20h():
    # Forgo Recall at the last campfire of a winning game. The same boss
    # actions now end at VictoryRoom, without ever going to Act IV.
    base = next(r for r in read(DATA / "previous.jsonl.gz") if r["index"] == 5811)
    actions = base["actions"][:761] + [207] + base["actions"][762:892]
    ending = {
        "act": 3,
        "floor": 52,
        "outcome": "VICTORY",
        "keys": 2,
        "heart_killed": 0,
        "last_encounter": "Awakened One",
    }
    replay = Replay()
    replay.play(base["game_seed"], actions, ending)
    assert terminal(ending) == (52, 1, 1, 1, 1, 1, 0, 0, 0)
    assert replay.counts["kills"] == 0
    with pytest.raises(ValueError, match="terminal"):
        terminal(dict(ending, keys=3))
    with pytest.raises(ValueError, match="mismatch"):
        replay.play(base["game_seed"], actions, dict(ending, heart_killed=1))


@pytest.mark.parametrize("directory", ["search", "retry", "lost", "evaluation"])
def test_sensitivity_counts_match_the_archived_paired_worlds(directory):
    folder = DATA / directory
    with (folder / "sensitivity.csv").open(encoding="utf8") as f:
        saved = list(csv.DictReader(f))
    records = list(read(folder / "draws.jsonl.gz"))
    assert len(records) == len({(r["index"], r["step"]) for r in records}) > 0
    assert all(len(r["draws"]) == 512 for r in records)
    assert saved == [{k: str(v) for k, v in row.items()} for r in records for row in outcomes(r)]
    if directory == "evaluation":
        expected = [(row["index"], offer["step"], k) for row, (offer, k) in interventions(folder)]
        assert [(r["index"], r["step"], r["kind"]) for r in records] == expected
        assert len(expected) == 6


def test_held_out_ablation_only_counts_starts_once_and_controls_for_extra_examples():
    folder = DATA / "development"
    report = json.loads((folder / "ablation.json").read_text(encoding="utf8"))
    arms = report["arms"]
    assert list(arms) == ["combined", *SOURCES]
    for a, b in (("single", "lookahead"), ("expanded", "paired")):
        assert arms[a]["training_comparisons"] == arms[b]["training_comparisons"]
        assert (
            sum(arms[a]["training_comparisons"])
            == 3 * load_policy(DATA, b if b == "paired" else a)["comparisons"]
        )
    with gzip.open(folder / "ablation.csv.gz", "rt", encoding="utf8") as stream:
        data = np.loadtxt(stream, delimiter=",", skiprows=1, dtype=np.int32)
    assert data.shape == (32768, 15)
    assert np.array_equal(data[:, 0], np.arange(32768))
    assert np.array_equal(data[:, 1], fold(data[:, 0]))
    steps, edits = data[:, 7:11], data[:, 11:]
    assert np.array_equal(steps == -1, edits == 0)
    assert np.isin(edits, [0, 1, 2]).all()
    assert ((data[:, 3:7] == data[:, 2:3]) | (edits > 0)).all()
    values = {}
    for j, (m, arm) in enumerate(arms.items()):
        values[m] = data[:, 2 + j, None] >= np.array([*STAGES, 57])
        assert arm["counts"] == dict(zip(METRICS, values[m].sum(0).tolist(), strict=True))
        if j:
            assert arm["changed_games"] == (edits[:, j - 1] > 0).sum()
            assert arm["changed_twice"] == (edits[:, j - 1] == 2).sum()
    for a, b in combinations(arms, 2):
        assert report["paired"][f"{a} -> {b}"] == compare(values[a], values[b])


def test_held_out_policy_selects_terror_and_keeps_the_winning_followups():
    directory = DATA / "development"
    report = json.loads((directory / "ablation.json").read_text(encoding="utf8"))
    policy = load_policy(directory / "fold-3", "paired")
    parent = next(r for r in read(DATA / "search" / "wins.jsonl.gz") if r["index"] == 32628)
    assert fold(parent["index"]) == 3
    assert policy["comparisons"] == report["arms"]["paired"]["training_comparisons"][3]
    edit, kind = winning_edit(parent)
    assert kind == "single" and name(edit, "other") == "Terror+"
    root = next(r for r in parent["branches"] if r["first"] == edit)
    moves = actions_for(parent, root, kind)
    ending = dict(
        root[kind],
        index=parent["index"],
        game_seed=parent["game_seed"],
        actions=moves,
        changes=[[edit["step"], edit["prior"], edit["other"]]],
    )
    assert (parent["floor"], len(moves), ending["heart_killed"], ending["hp"]) == (24, 1057, 1, 9)
    check_changes(ending, parent, policy, Replay())
    check_changes(ending, parent, load_policy(DATA, "paired"), Replay())


def test_viewer_distinguishes_local_recommendations_from_playing_all_the_way(tmp_path):
    path = tmp_path / "comparison.html"
    sampled_viewer(DATA, path)
    html = path.read_text(encoding="utf8")
    records = json.loads(html.split('id="cases">', 1)[1].split("</script>", 1)[0])
    assert len({r["seed"] for r in records}) == 18
    (preview,) = [r["sample"] for r in records[0]["roots"] if "sample" in r]
    assert preview == sensitivity(next(read(DATA / "preview.jsonl.gz")))
    initial = [r for r in records if not r["retry"] and not r["public_case"]]
    assert len(initial) == 16  # 15 training wins plus the previous example
    assert sum(r["plays"]["paired"]["heart_killed"] for r in initial) == 1
    terror = next(r for r in records if r["seed"] == "K5D4MWZMJM6I")
    first = next(r["first"] for r in terror["roots"] if r["first"]["step"] == 194)
    assert first["moves"] == ["SKIP", "Terror+"]
    assert first["picks"] == {"combined": 0, "single": 0, "paired": 1}
    assert terror["plays"]["paired"] == {"edits": 1, "floor": 57, "heart_killed": 1, "hp": 9}
    late = next(r for r in records if r["seed"] == "2B8WI9GC8RM5U" and r["retry"])
    assert late["base"]["floor"] == 56 and late["plays"]["paired"]["floor"] == 16
    public = {r["public_case"]: r for r in records if r["public_case"]}
    assert set(public) == {"lost", "gained"}
    for label, row in public.items():
        (root,) = (v for v in row["roots"] if "sample" in v)
        assert root["first"]["picks"]["paired"] == 1
        assert row["base"]["heart_killed"] == (label == "lost")
        assert (
            root["single"]["heart_killed"]
            == row["plays"]["paired"]["heart_killed"]
            == (label == "gained")
        )
    # The entire fresh exposure remains excluded from every training statistic.
    for row in read(DATA / "evaluation" / "examples.jsonl.gz"):
        assert row["split"] == "eval"
        Replay().search(row)
        with pytest.raises(ValueError, match="training parent"):
            train_parent(row, row["index"])


@pytest.mark.parametrize("panel", ["development", "evaluation", "online"])
def test_paired_reports_can_be_recounted_from_every_start(panel):
    directory = DATA / panel
    report = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    sizes = {
        "development": (918541, 32768),
        "evaluation": (918542, 262144),
        "online": (918542, 16384),
    }
    assert report["start"] == 0 and (report["seed"], report["games"]) == sizes[panel]
    modes = list(report["arms"])
    assert modes == ["combined", "single", "paired"] + (["rewards"] if panel == "online" else [])
    stages = {stage: i for i, stage in enumerate(("0", *METRICS))}
    ranks = np.empty((report["games"], len(modes)), dtype=np.uint8)
    with gzip.open(directory / "milestones.csv.gz", "rt", encoding="utf8") as stream:
        data = csv.reader(stream)
        assert next(data) == ["index", *modes]
        for i, (index, *row) in zip(range(len(ranks)), data, strict=True):
            assert int(index) == i and len(row) == len(modes)
            ranks[i] = [stages[v] for v in row]
    values = {}
    for j, (mode, arm) in enumerate(report["arms"].items()):
        matrix = ranks[:, j, None] > np.arange(len(METRICS))
        values[mode] = matrix
        assert list(arm["counts"].items()) == list(
            zip(METRICS, matrix.sum(0).tolist(), strict=True)
        )
        assert arm["wins"] == np.flatnonzero(matrix[:, -1]).tolist()
        if mode in ("single", "paired"):
            assert arm["policy"] == fingerprint(load_policy(DATA, mode))
    for a, b in combinations(modes, 2):
        assert report["paired"][f"{a} -> {b}"] == compare(values[a], values[b])
    late = {}
    for ending in read(directory / "late.jsonl.gz"):
        mode, i = ending["variant"], ending["index"]
        assert 0 <= i < len(ranks) and (mode, i) not in late and ending["floor"] >= 50
        assert (ending["second"] is not None) == (ending["floor"] >= 51)
        if ending["second"]:
            assert ending["first"]["step"] < ending["second"]["step"]
            assert ending["first"]["boss"] != ending["second"]["boss"]
        for entry in (ending["first"], ending["second"]):
            if entry:
                assert entry["hp"] > 0 and entry["potions"] >= 0
        assert tuple(terminal(ending)[1:]) == tuple(values[mode][i])
        late[mode, i] = ending
    assert len(late) == sum(arm["counts"]["50"] for arm in report["arms"].values())
    won = {(m, i) for m, arm in report["arms"].items() for i in arm["wins"]}
    others = {(m, i) for m in modes for _, i in won} - won
    replay = Replay()
    for path, expected in (("wins.jsonl.gz", won), ("other-lines.jsonl.gz", others)):
        for row in read(directory / path):
            expected.remove((row["variant"], row["index"]))
            assert bool(row["heart_killed"]) == (path == "wins.jsonl.gz")
            seed = eval_seed(report["seed"], row["index"])
            assert row["game_seed"] == str(seed) and row["split"] == "eval"
            replay.play(seed, row["actions"], row, offers=False)
            assert tuple(terminal(row)[1:]) == tuple(values[row["variant"]][row["index"]])
            if row["floor"] >= 50:
                assert late[row["variant"], row["index"]] == late_ending(row, replay.schema)
        assert not expected


def test_guarded_boss_diagnostic_uses_same_entry_and_keeps_early_deaths(tmp_path, monkeypatch):
    directory = DATA / "development"
    records = read(directory / "bosses.jsonl.gz")
    first = next(iter(records))
    games = first["index"] + 1
    monkeypatch.setattr(silent_pairs_boss, "GAMES", games)
    rows = [first]
    for row in records:
        if row["index"] != first["index"]:
            break
        rows.append(row)
    with (
        gzip.open(directory / "milestones.csv.gz", "rt", encoding="utf8") as stream,
        gzip.open(tmp_path / "milestones.csv.gz", "wt", encoding="utf8") as dest,
    ):
        dest.writelines(islice(stream, games + 1))
    report = silent_pairs_boss.summarize(rows, tmp_path)
    assert report["games"] == games > 1
    assert report["entrances"] == len(rows)
    for m in silent_pairs_boss.MODES:
        reached = int(any(m in r["modes"] for r in rows))
        assert report["counts"][m]["50"] == report["counts"][m + "_guarded"]["50"] == reached
    with pytest.raises(ValueError, match="development panel"):
        silent_pairs_boss.summarize([], tmp_path)
    first["entry"]["hp"] += 1
    with pytest.raises(ValueError, match="Mismatched boss entrance"):
        silent_pairs_boss.summarize(rows, tmp_path)


def test_heart_report_uses_every_arrival_and_counts_losses_in_both_directions():
    directory = DATA / "evaluation"
    source = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    report = json.loads((directory / "hearts.json").read_text(encoding="utf8"))
    rows = list(read(directory / "hearts.jsonl.gz"))
    assert report == heart_summary(rows, False, source["games"], source["seed"])
    expected = set()
    with gzip.open(directory / "milestones.csv.gz", "rt", encoding="utf8") as stream:
        for record in csv.DictReader(stream):
            for m in ("combined", "paired"):
                if record[m] in ("56", "heart_killed"):
                    expected.add((int(record["index"]), m, int(record[m] == "heart_killed")))
    for r in rows:
        expected.remove((r["index"], r["kind"], r["win"]))
    assert not expected
    for m in ("combined", "paired"):
        assert report[m]["actor_wins"] == source["arms"][m]["wins"]
        assert report[m]["paths"] == source["arms"][m]["counts"]["56"]


def test_online_comparison_matches_the_same_unselected_prefix():
    def milestones(name):
        with gzip.open(DATA / name / "milestones.csv.gz", "rt", encoding="utf8") as stream:
            yield from csv.DictReader(stream)

    main = islice(milestones("evaluation"), 16384)
    for row, extra in zip(main, milestones("online"), strict=True):
        extra.pop("rewards")
        assert row == extra
    main_late = (r for r in read(DATA / "evaluation" / "late.jsonl.gz") if r["index"] < 16384)
    online_late = (r for r in read(DATA / "online" / "late.jsonl.gz") if r["variant"] != "rewards")
    assert list(main_late) == list(online_late)
    with (DATA / "online" / "cost.csv").open(encoding="utf8") as stream:
        for start, item in zip(range(0, 16384, 2048), csv.DictReader(stream), strict=True):
            assert int(item["start"]) == start and int(item["games"]) == 2048
            assert int(item["compare_steps"]) >= max(
                int(item[m + "_actions"]) for m in ("combined", "single", "paired")
            )
            assert int(item["rewards_steps"]) >= int(item["rewards_actions"])
