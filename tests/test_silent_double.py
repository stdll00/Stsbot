import csv
import gzip
import json
from collections import Counter, deque
from itertools import combinations, groupby, pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from sts_env import eval_seed

from scripts.play_browser import parse_seed
from scripts.silent_double import (
    DATA,
    ROOT,
    STAGES,
    checked_block,
    checkpoint,
    common_entries,
    guard_prefix,
    observe_boss,
    summarize,
)
from scripts.silent_double_changes import compare_change, intervention
from scripts.silent_forecast import Panel, Run, Runner, write_rows
from scripts.silent_horizon_fit import read
from scripts.verify_silent_forecast import check_panel, compare, replay, validate
from stsbot.a20.environment import Runs
from stsbot.a20.keys import KeyGuard
from stsbot.a20.silent_forecast import Decision, DoubleBoss, Forecast


def test_double_clear_outranks_first_clear_count_and_resources():
    decision = DoubleBoss(50, 1, (1, 2, 3), False)
    miss = [0, 0, 0, 0, 0]
    rich = [0, 0, 0, 80, 3]
    win = [1, 1, 2, 9, 0]
    scores = np.array([[rich, rich], [win, miss], [miss, miss]])
    assert decision.survivors(scores, 4) == [0, 1]
    assert decision.select(scores) == 1
    assert check_panel(decision, 2, scores.tolist()) == 1
    assert decision.select(scores[::-1]) == 1


def test_double_prices_potions_at_entry_even_if_consumed_in_fight_two():
    decision = DoubleBoss(50, 1, (1, 2), False)
    # Both alternatives use one potion. Only the second kept it for fight two.
    scores = np.array([[[1, 20, 1, 24, 0]] * 2, [[1, 2, 1, 21, 1]] * 2])
    assert decision.survivors(scores, 4) == [0, 1]
    assert decision.select(scores) == 1
    scores[1, :, 3] = 20
    assert decision.select(scores) == 0
    scores[1, :, 3:] = [18, 0]
    assert decision.survivors(scores, 4) == [0]
    special = DoubleBoss(50, 1, (1, 2), True)
    assert special.survivors(scores, 4) == [0, 1]
    assert special.select(scores[::-1]) == 0


def test_keep_ties_disallows_only_resource_only_overrides():
    default = DoubleBoss(50, 1, (1, 2), False, guarded=True)
    keep = DoubleBoss(50, 1, (1, 2), False, guarded=True, keep_ties=True)
    scores = np.array([[[0, 0, 0, 10, 0]] * 2, [[0, 0, 0, 12, 1]] * 2])
    assert default.survivors(scores, 4) == keep.survivors(scores, 4) == [0, 1]
    assert default.select(scores) == 1 and keep.select(scores) == 0
    scores[0, 0, 3] = 0
    assert default.select(scores) == keep.select(scores) == 1
    scores[0, 0, 3] = 60
    scores[1, 1, :2] = [1, 1]
    assert default.select(scores) == keep.select(scores) == 1


def test_reaching_second_fight_has_value_but_a_cheaper_first_death_does_not():
    decision = DoubleBoss(50, 1, (1, 2), False)
    scores = np.array([[[0, 0, 1, 0, 0]] * 2, [[0, 0, 0, 0, 0]] * 2])
    assert decision.select(scores) == 0
    assert decision.survivors(scores, 4) == [0]
    scores[1, 0, 3] = 1
    assert decision.select(scores) == 1
    assert decision.survivors(scores, 4) == [0, 1]


@pytest.mark.parametrize("trials", [2, 3, 4, 7, 16])
@pytest.mark.parametrize("actor_win", ["early", "late", "never"])
def test_guard_screens_actor_then_uses_the_same_worlds_for_challengers(trials, actor_win):
    draws = []
    real = SimpleNamespace(copy=lambda: SimpleNamespace(determinize=draws.append))
    run = SimpleNamespace(snapshot=lambda: real, episode=real, actions=[], forecasts=[])
    d = DoubleBoss(50, 4, (11, 12, 13), False, guarded=True)
    panel = Panel(run, d, trials)
    ready = deque(panel.tasks())
    assert [m for _, m, _ in ready] == [11] * panel.first
    win_at = {"early": 0, "late": trials - 1, "never": -1}[actor_win]
    while ready[0][2] is not run:
        _, _, (_, k, j) = ready.pop()
        won = int(k == 1 or (k == 0 and j == win_at))
        panel.results[k, j, 3] = won * 10
        panel.complete(k, j, won, won, ready)
    pick = int(actor_win == "never")
    assert list(ready) == [(real, d.actions[pick], run)]
    results = run.forecasts[0]["results"]
    assert check_panel(d, trials, results) == pick
    seeds = d.seeds(0, trials)
    if 0 <= win_at < panel.first:
        assert draws == seeds[: panel.first] and results[1:] == [[], []]
        with pytest.raises(ValueError, match="after an actor win"):
            check_panel(d, trials, [results[0], results[0], []])
    else:
        assert draws == seeds[: panel.first] + seeds
        assert list(map(len, results)) == [trials, trials, panel.first]
        with pytest.raises(ValueError, match="Missing challenger"):
            check_panel(d, trials, [results[0], [], results[2]])


@pytest.mark.parametrize(
    "bad", [[1, 1, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 6], [0, 0, 0, -1, 0]]
)
def test_rejects_missing_or_impossible_second_fight(bad):
    decision = DoubleBoss(50, 3, (5, 7), False)
    with pytest.raises(ValueError):
        check_panel(decision, 2, [[bad, bad]] * 2)
    with pytest.raises(ValueError):
        check_panel(Decision(50, 3, (5, 7), False), 2, [[[1, 1, 0, 10, 1]] * 2] * 2)


@pytest.fixture(scope="module")
def bosses():
    # A Fairy in a Bottle is carried into the second fight and spent there.
    row = next(r for r in read(DATA / "validation" / "wins.jsonl.gz") if r["index"] == 14922)
    schema = Runs(1, 2026, character="silent").schema
    return row, observe_boss(schema, row), schema


def test_planners_share_the_same_offered_actions_and_only_double_crosses_rooms(bosses):
    row, trace, schema = bosses
    plan = Forecast(schema, {})
    for floor in (50, 51):
        step = trace[floor]["step"]
        run = Run(row["index"], int(row["game_seed"]), row["actions"][:step])
        obs = run.snapshot().observation()
        first = row["actions"][step]
        offered = np.flatnonzero(obs["mask"][0])
        plans = {
            variant: plan.decision(
                obs, 0, first, offered, None, route=True, battle=False, boss_mode=variant
            )
            for variant in ("first", "split", "double", "guarded", "no_tiebreak")
        }
        assert (plans["first"] is not None) == (floor == 50)
        assert plans["split"].actions == plans["double"].actions
        assert type(plans["split"]) is Decision
        assert isinstance(plans["double"], DoubleBoss) == (floor == 50)
        assert type(plans["guarded"]) is type(plans["double"])
        assert plans["guarded"].guarded and not plans["double"].guarded
        if floor == 50:
            assert plans["no_tiebreak"].keep_ties and plans["no_tiebreak"].guarded
        else:
            assert plans["no_tiebreak"] == plans["guarded"]
        obs["scalars"][0, plan.s["runic_dome"]] = 1
        assert (
            plan.decision(
                obs, 0, first, offered, None, route=True, battle=False, boss_mode="double"
            )
            is None
        )


def test_second_boss_is_resampled_and_the_real_game_is_untouched(bosses):
    row, trace, schema = bosses
    step = trace[51]["step"] - 2
    finish, click = row["actions"][step : step + 2]
    opponent = schema.col("scalars", "act_boss_id")
    draws = []
    for hidden in (18, 90):
        run = Run(row["index"], int(row["game_seed"]), row["actions"][:step])
        real = run.snapshot()
        real.determinize(hidden)
        decision = DoubleBoss(50, 1, (finish,), False)
        panel = Panel(run, decision, 16)
        sequence = []
        for world, action, _ in panel.tasks():
            assert not world.step(action)
            assert not world.step(click)
            sequence.append(world.observation()["scalars"][0, opponent])
        assert real.observation()["scalars"][0, schema.col("scalars", "floor")] == 50
        draws.append(sequence)
    assert draws[0] == draws[1] and len(set(draws[0])) == 2


def test_guarded_resume_stops_at_first_changed_hand_and_remembers_the_turn(bosses):
    row, trace, _ = bosses
    step = trace[50]["step"]
    actor = row["actions"][step]
    win, loss = [1, 10, 1, 21, 1], [0, 0, 1, 0, 0]
    event = {
        "step": step,
        "floor": 50,
        "turn": 1,
        "choices": [actor, 0],
        "hp_sensitive": False,
        "results": [[win, loss, loss, loss], [win] * 4],
        "pick": 1,
    }
    # Even a corrupt suffix is never replayed past the first changed action.
    old = dict(
        row,
        variant="double",
        actions=row["actions"][:step] + [-1],
        forecasts=[*row["forecasts"], event, {}],
    )
    ep, move, run = guard_prefix(old)
    assert move == actor and run.previous == (50, 1)
    assert ep.observation()["mask"][0, move]
    assert run.actions == row["actions"][:step]
    assert run.forecasts[-1] == dict(event, results=[[win, loss], []], pick=0)
    assert event["pick"] == 1 and len(event["results"][0]) == 4
    same = dict(row, variant="double", forecasts=[*row["forecasts"], dict(event, pick=0)])
    cached = guard_prefix(same)
    assert cached["variant"] == "guarded" and cached["actions"] == row["actions"]
    assert cached["forecasts"] == run.forecasts
    resources = dict(event, results=[[[0, 0, 1, 8, 0]] * 4, [[0, 0, 0, 8, 1]] * 4])
    previous = dict(old, variant="guarded", forecasts=[*row["forecasts"], resources])
    _, move, resumed = guard_prefix(previous)
    assert move == actor and resumed.previous == (50, 1)
    assert resumed.forecasts[-1] == dict(resources, pick=0)
    assert guard_prefix(cached)["variant"] == "no_tiebreak"


@pytest.mark.parametrize("last_floor", [50, 51, 57])
def test_rollout_records_only_live_second_boss_resources(bosses, last_floor):
    row, trace, schema = bosses
    if last_floor != 57:
        starts = read(ROOT / "evaluation" / "combined.jsonl.gz")
        row = next(r for r in starts if r["floor"] == last_floor)
        trace = observe_boss(schema, row)
    game = Runs(1, 2026, character="silent")
    guard = KeyGuard(game.schema)
    rule = SimpleNamespace(kind=guard.s["decision_kind"])
    runner = Runner(SimpleNamespace(game=game, guard=guard, rule=rule), 2)
    step = trace[50]["step"]
    run = Run(row["index"], int(row["game_seed"]), row["actions"][:step])
    action = row["actions"][step]
    panel = Panel(run, DoubleBoss(50, 1, (action,), False), 2)
    panel.pending = 2
    runner.ready.append((run.snapshot(), action, (panel, 0, 0)))
    moves = np.zeros(1, dtype=np.int32)
    runner.fill(iter(()), moves)
    for move in row["actions"][step:]:
        moves[0] = move
        out = game.step(moves)
        runner.resolve(out, out["terminated"].astype(bool))
        if not runner.active[0]:
            break
    assert panel.pending == 1
    assert not runner.awaiting_second[0]
    if last_floor == 57:
        assert out["scalars"][0, guard.s["floor"]] == 51
        assert panel.results[0, 0].tolist() == [1, 18, 1, 39, 1]
        assert not np.count_nonzero(out["potions"][0, :, guard.potion_id])
    else:
        # A death resets the slot immediately. It must neither create a
        # fictitious entry nor erase the reserves recorded on a real one.
        assert out["terminated"][0]
        assert panel.results[0, 0, :2].tolist() == [0, 0]
        entry = trace.get(51, {"hp": 0, "potions": 0})
        assert panel.results[0, 0, 3:].tolist() == [entry["hp"], entry["potions"]]


def test_checkpoint_has_no_future_and_rejects_changed_history(bosses, tmp_path):
    row, trace, _ = bosses
    step = trace[50]["step"]
    altered = dict(row, actions=row["actions"][: step - 1] + [-1], forecasts=[{"step": step}])
    _, action, run = checkpoint(altered, step)
    assert run.actions + [action] == row["actions"][:step]
    assert not run.forecasts
    path = tmp_path / "part.jsonl.gz"
    write_rows(path, [dict(altered, variant="double")])
    with pytest.raises(ValueError, match="Changed actions"):
        checked_block([row], [trace], "double", path)


def test_summarize_keeps_earlier_failures_and_second_boss_losses(bosses):
    row, trace, _ = bosses
    index = row["index"]
    lost = dict(row, index=index + 1, floor=51, heart_killed=0)
    arm, scores = summarize([row, lost], [trace, trace], index - 1, 4)
    assert scores.shape == (4, 6) and not scores[[0, 3]].any()
    assert arm["counts"] == {"50": 2, "51": 2, "52": 1, "55": 1, "56": 1, "heart_killed": 1}
    assert arm["entry_totals"] == {"hp": 78, "potions": 2}
    with pytest.raises(ValueError, match="duplicate"):
        summarize([row, row], [trace, trace], index, 2)
    with pytest.raises(ValueError, match="resources"):
        summarize([row], [{}], index, 1)


def test_reserves_only_compare_common_second_fights():
    a = {51: {"hp": 12, "potions": 2}}
    b = {51: {"hp": 16, "potions": 1}}
    assert common_entries([a, {}, a], [b, b, {}]) == {
        "starts": 1,
        "hp_change": 4,
        "potions_change": -1,
    }


def test_reserved_games_are_distinct_from_both_exploratory_cohorts():
    seen = set()
    for seed in (918460, 918477, 918492):
        current = {eval_seed(seed, i) for i in range(32768)}
        assert len(current) == 32768 and current.isdisjoint(seen)
        seen.update(current)


def test_offline_comparison_stops_before_the_logged_change_and_rejects_other_branches(bosses):
    row, trace, _ = bosses
    t = trace[50]["step"]
    move = row["actions"][t]
    event = {"step": t, "choices": [move + 1, move], "pick": 1}
    altered = dict(row, forecasts=[*row["forecasts"], event], actions=row["actions"][:t] + [-1])
    point = intervention(altered, event, 0)
    assert point.actions == row["actions"][:t] and point.forecasts == row["forecasts"]
    assert point.snapshot().observation()["mask"][0, move]
    old = dict(row, actions=point.actions + [move + 1], floor=56, heart_killed=0)
    assert compare_change(old, row, event) == ("56", "heart_killed")
    with pytest.raises(ValueError, match="branch"):
        compare_change(row, row, event)
    with pytest.raises(ValueError, match="branch"):
        compare_change(dict(old, actions=[-1] + old["actions"][1:]), row, event)


@pytest.mark.parametrize("panel", ["evaluation", "validation"])
def test_changes_chain_back_to_paired_outcomes_and_sample_counts(panel):
    folder = ROOT / panel
    report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    with gzip.open(folder / "milestones.csv.gz", "rt", encoding="utf8") as f:
        starts = list(csv.DictReader(f))
    with gzip.open(folder / "changes.csv.gz", "rt", encoding="utf8") as f:
        changes = list(csv.DictReader(f))
    cost = report["arms"]["guarded"]["search"]
    assert Counter(c["reason"] for c in changes) == {
        **cost["50"]["changed_for"],
        "second": cost["51"]["changed"],
    }
    previous = -1
    changed = set()
    for i, steps in groupby(changes, key=lambda c: int(c["index"])):
        assert i > previous
        previous = i
        changed.add(i)
        items = list(steps)
        assert items[0]["before"] == starts[i]["combined"]
        assert items[-1]["after"] == starts[i]["guarded"]
        for k, item in enumerate(items, 1):
            assert int(item["k"]) == k and item["before"] in STAGES and item["after"] in STAGES
            assert parse_seed(item["seed"]) == eval_seed(report["seed"], i)
            assert item["floor"] == ("51" if item["reason"] == "second" else "50")
        for a, b in pairwise(items):
            assert int(a["step"]) < int(b["step"]) and a["after"] == b["before"]
    assert all(i in changed or s["combined"] == s["guarded"] for i, s in enumerate(starts))


@pytest.mark.parametrize("panel", ["evaluation", "validation", "fresh"])
def test_published_starts_resources_comparisons_and_wins(panel):
    folder = ROOT / panel
    report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    seed = {"evaluation": 918460, "validation": 918477, "fresh": 918492}[panel]
    assert (report["seed"], report["start"], report["games"]) == (seed, 0, 32768)
    arms = report["arms"]
    expected = (
        ["combined", "guarded"]
        if panel == "fresh"
        else ["combined", "first", "split", "double", "guarded", "no_tiebreak"]
    )
    assert list(arms) == expected
    with gzip.open(folder / "milestones.csv.gz", "rt", encoding="utf8") as f:
        table = list(csv.DictReader(f))
    assert [int(r["index"]) for r in table] == list(range(report["games"]))
    ranks = {name: i for i, name in enumerate(("0", *STAGES))}
    matrices = {}
    wins = []
    for name, arm in arms.items():
        levels = np.array([ranks[r[name]] for r in table])
        scores = levels[:, None] > np.arange(len(STAGES))
        matrices[name] = scores
        assert np.array_equal(scores[:, 0], matrices["combined"][:, 0])
        assert dict(zip(STAGES, scores.sum(0).tolist(), strict=True)) == arm["counts"]
        assert np.flatnonzero(scores[:, -1]).tolist() == arm["wins"]
        wins.extend((name, i) for i in arm["wins"])
        for cost in arm["search"].values():
            assert cost["samples"] <= cost["budget"]
            assert cost["actor_only"] + cost["changed"] <= cost["decisions"]
            if "changed_for" in cost:
                assert sum(cost["changed_for"].values()) == cost["changed"]
    assert report["paired"] == {
        f"{a} -> {b}": compare(matrices[a], matrices[b], STAGES) for a, b in combinations(arms, 2)
    }
    source = folder / "source" if panel == "fresh" else DATA / panel
    reference = json.loads((source / "summary.json").read_text(encoding="utf8"))
    assert (reference["seed"], reference["start"], reference["games"]) == (seed, 0, 32768)
    baseline = reference["arms"]["combined"]
    assert baseline["wins"] == arms["combined"]["wins"]
    for stage in set(STAGES) - {"52"}:
        assert baseline["counts"][stage] == arms["combined"]["counts"][stage]
    with gzip.open(source / "milestones.csv.gz", "rt", encoding="utf8") as f:
        original = [
            int(r["index"])
            for r in csv.DictReader(f)
            if r["combined"] in {"50", "51", "55", "56", "heart_killed"}
        ]
    assert np.flatnonzero(matrices["combined"][:, 0]).tolist() == original
    with gzip.open(folder / "entries.csv.gz", "rt", encoding="utf8") as f:
        entries = list(csv.DictReader(f))
    resources = {name: [] for name in arms}
    parents = read(folder / "combined.jsonl.gz")
    for i, r, parent in zip(original, entries, parents, strict=True):
        assert validate(parent, seed, i) == ("combined", False, 4)
        assert int(r["index"]) == i and parse_seed(r["seed"]) == eval_seed(seed, i)
        assert r["boss50"] and int(r["hp50"]) > 0 and 0 <= int(r["potions50"]) <= 5
        assert matrices["combined"][i].tolist() == [
            *(parent["floor"] >= int(stage) for stage in STAGES[:-1]),
            bool(parent["heart_killed"]),
        ]
        for name in arms:
            hp, pots = r[f"{name}_hp51"], r[f"{name}_potions51"]
            if matrices[name][i, 1]:
                assert int(hp) > 0 and 0 <= int(pots) <= 5 and r[f"{name}_boss51"]
                resources[name].append({51: {"hp": int(hp), "potions": int(pots)}})
            else:
                assert hp == pots == r[f"{name}_boss51"] == ""
                resources[name].append({})
    for name, marks in resources.items():
        assert arms[name]["entry_totals"] == {
            k: sum(t[51][k] for t in marks if t) for k in ("hp", "potions")
        }
        if name != "combined":
            assert (
                common_entries(resources["combined"], marks) == arms[name]["common_with_combined"]
            )
    if "split" in arms:
        assert resources["first"] == resources["split"]
        assert arms["no_tiebreak"]["search"]["50"]["changed_for"]["resources"] == 0
    winners = list(read(folder / "wins.jsonl.gz"))
    assert [(r["variant"], r["index"]) for r in winners] == wins
    assert all(r["heart_killed"] for r in winners)
    if winners:
        replay(winners, Counter())
