from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.silent_double import (
    DATA,
    checked_block,
    checkpoint,
    guard_prefix,
    observe_boss,
    summarize,
)
from scripts.silent_forecast import Panel, Run, Runner, write_rows
from scripts.silent_horizon_fit import read
from scripts.verify_silent_forecast import check_panel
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
            for variant in ("first", "split", "double", "guarded")
        }
        assert (plans["first"] is not None) == (floor == 50)
        assert plans["split"].actions == plans["double"].actions
        assert type(plans["split"]) is Decision
        assert isinstance(plans["double"], DoubleBoss) == (floor == 50)
        assert type(plans["guarded"]) is type(plans["double"])
        assert plans["guarded"].guarded and not plans["double"].guarded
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


def test_rollout_crosses_first_win_and_map_then_stops_at_second_win(bosses):
    row, trace, _ = bosses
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
    assert out["scalars"][0, guard.s["floor"]] == 51
    assert panel.results[0, 0].tolist() == [1, 18, 1, 39, 1]
    assert not np.count_nonzero(out["potions"][0, :, guard.potion_id])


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
