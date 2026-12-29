import csv
import gzip
import json
from collections import Counter, defaultdict, deque
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from sts_env import eval_seed

from scripts import silent_forecast
from scripts.play_browser import parse_seed
from scripts.silent_forecast import DATA, Panel, Pilot, Run
from scripts.silent_horizon_fit import DRAWS, checked, fit, parents, read, utility
from scripts.verify_silent_forecast import (
    METRICS,
    check_panel,
    compare,
    probe_heart,
    recordings,
    replay,
    save_report,
    validate,
)
from scripts.watcher_archive import trace
from stsbot.a20.environment import Runs
from stsbot.a20.silent_forecast import Decision, Forecast, combat_options, pick_card

HEART_REPORTS = ("heart", "validation")


def test_frozen_draft_is_reproducible_from_matched_futures():
    samples = (r for i in range(4) for r in read(DATA / f"cards-{i}.jsonl.gz"))
    policy = json.loads((DATA / "draft.json").read_text(encoding="utf8"))
    assert fit(samples) == policy
    assert policy["offers"] == 1280
    assert policy["branches"] == 15396


def test_card_credit_uses_the_same_world_skip_and_counts_losses():
    # The higher floor comes from the draw. It should cancel within each pair.
    worlds = [{"results": [[f, 1, "DEATH", 0], [f, 1, "DEATH", 0]]} for f in (8, 12, 15)]
    row = {"floor": 5, "names": ["Dash", ""], "worlds": worlds}
    assert fit([row])["values"]["Dash"] == 0
    worlds[0]["results"][0] = [6, 1, "DEATH", 0]
    assert fit([row])["values"]["Dash"] < 0
    with pytest.raises(ValueError):
        fit([dict(row, worlds=worlds[:-1])])
    worlds[0]["results"].pop(0)
    with pytest.raises(ValueError, match="Incomplete comparison"):
        fit([row])


def test_training_rejects_foreign_world_or_changed_offer(tmp_path):
    p = tmp_path / "rows.gz"
    expected = {"prior": 10, "choices": [10, 12], "worlds": []}
    seeds = list(range(DRAWS))
    for prior, schedule in [(10, [1, 2, 0]), (9, seeds)]:
        row = dict(expected, prior=prior, worlds=[{"seed": str(x)} for x in schedule])
        p.write_bytes(gzip.compress(json.dumps(row).encode()))
        with pytest.raises(ValueError):
            list(checked([(None, expected, seeds)], p))


def test_training_rejects_false_kills_and_relabeled_seed_panels(tmp_path):
    with pytest.raises(ValueError, match="Invalid continuation"):
        utility([56, 4, "VICTORY", 1], 1)
    first = next(read(DATA / "parents.jsonl.gz"))
    path = tmp_path / "parents.jsonl.gz"
    silent_forecast.write_rows(path, [dict(first, seed=first["seed"] + 1)])
    with pytest.raises(ValueError, match="training starts"):
        parents(path)


def test_draft_protects_scaling_full_damage_decks_and_non_card_rewards():
    row = {
        "floor": 2,
        "names": ["", "Backstab", "After Image"],
        "choices": [1, 2, 3],
        "counts": {"Strike_G": 5},
        "up": [0, 0, 0],
    }
    values = {"Backstab": 9}
    assert pick_card(row, 1, values) == 2
    assert pick_card(row, 1, {"Backstab": 2}) == 1
    assert pick_card(row, 3, values) == 3
    assert pick_card(row, 99, values) == 99
    assert pick_card(dict(row, counts={"Blade Dance": 3}), 1, values) == 1
    assert pick_card(dict(row, floor=16), 1, values) == 1


def test_combat_pruning_retains_targets_and_distinct_versions():
    # PLAY indexes 2/9 are two copies aimed at monster zero. Move 3 changes target.
    cards = np.zeros((3, 15), dtype=np.int32)
    cards[:, 0] = 1
    cards[:, 2] = [0, 1, 2]
    cards[2, 4] = 1
    obs = {"cards": cards, "cards_b": np.zeros((3, 12), dtype=np.int32), "mask": np.ones(20, bool)}
    assert combat_options(obs, 2, [9, 0, 3, 16, -1], idle=False) == (2, 3, 16)
    assert combat_options(obs, 2, [0, 9, 3, 16], idle=True) == (2, 0, 3)
    cards[1, 6] = 2
    assert combat_options(obs, 2, [9], idle=False) == (2, 9)
    cards[1, 6] = 0
    obs["cards_b"][1, 4] = 1
    assert combat_options(obs, 2, [9], idle=False) == (2, 9)


@pytest.mark.parametrize("trials", range(2, 17))
def test_map_screen_never_discards_an_exit_that_can_meet_the_threshold(trials):
    d = Decision(5, 0, (1, 2), False)
    n = d.screen_size(trials)
    for a in range(n + 1):
        for b in range(n + 1):
            x = np.zeros((2, trials, 3), int)
            x[0, :a, 0] = 1
            x[1, :b, 0] = 1
            x[1, n:, 0] = 1  # Best possible outcome for the challenger.
            if d.select(x) == 1:
                assert d.survivors(x[:, :n], trials) == [0, 1]


def test_survival_first_and_threshold_relic_exception():
    d = Decision(6, 1, (2, 4), False)
    x = np.array([[[1, 12, 0], [1, 20, 0]], [[1, 8, 0], [1, 15, 0]]])
    assert d.survivors(x, 4) == [0]
    special = Decision(6, 1, (2, 4), True)
    assert special.survivors(x, 4) == [0, 1]
    assert special.select(x[::-1]) == 0
    assert d.select(x[::-1]) == 1
    x[1, 1] = [1, 99, 0]
    x[1, 0] = [0, 0, 0]
    assert d.select(x) == 0
    assert d.select(x[::-1]) == 1
    x[1] = x[0]
    assert d.select(x) == 0


def test_potion_saving_is_not_pruned_on_hp_alone():
    d = Decision(8, 1, (1, 2), False)
    x = np.array([[[1, 12, 1], [1, 20, 1]], [[1, 10, 0], [1, 18, 0]]])
    assert d.survivors(x, 4) == [0, 1]
    assert d.select(x) == 1


def test_a_cheaper_loss_does_not_override_the_actor():
    d = Decision(33, 2, (1, 2), False)
    losses = np.array([[[0, 0, 1], [0, 0, 1]], [[0, 0, 0], [0, 0, 0]]])
    assert d.select(losses) == 0
    assert check_panel(d, 2, losses.tolist()) == 0


class Snapshot:
    def copy(self):
        return SimpleNamespace(determinize=lambda seed: setattr(self, "draws", self.draws + [seed]))

    def __init__(self):
        self.draws = []


def test_paired_samples_never_touch_actual_state_and_resume_once_out_of_order():
    actual = Snapshot()
    run = SimpleNamespace(snapshot=lambda: actual, actions=[2, 3], episode=actual, forecasts=[])
    d = Decision(6, 1, (21, 22, 23), False)
    p = Panel(run, d, 4)
    first = list(p.tasks())
    assert len(first) == 6
    assert first[0][0] is first[2][0] and first[0][0] is not first[3][0]
    assert all(ep is not actual for ep, _, _ in first)
    ready = deque()
    for _, _, (_, k, j) in reversed(first):
        p.complete(k, j, 1, [18, 12, 24][k], ready)
    second = list(ready)
    ready.clear()
    assert [m for _, m, _ in second] == [21, 23, 21, 23]
    for _, _, (_, k, j) in reversed(second):
        p.complete(k, j, 1, [18, 12, 24][k], ready)
    assert list(ready) == [(actual, 23, run)]
    assert actual.draws == d.seeds(2, 4)
    assert len(set(actual.draws)) == 4
    assert not set(actual.draws).intersection(d.seeds(3, 4))
    log = run.forecasts[0]
    assert check_panel(d, 4, log["results"]) == log["pick"] == 2
    log["results"][1].append([1, 40, 0])
    with pytest.raises(ValueError, match="pruning"):
        check_panel(d, 4, log["results"])


@pytest.mark.parametrize("step", [27, 28], ids=["map", "elite"])
def test_hidden_reshuffle_does_not_change_sampled_continuations(step):
    # The first training game has an optional elite and enters it on the next step.
    row = next(read(DATA / "parents.jsonl.gz"))
    plan = Forecast(Runs(1, 2026, character="silent").schema, {})
    traces = []
    for hidden in [41, 89]:
        run = Run(row["index"], int(row["game_seed"]), row["actions"][:step])
        run.snapshot().determinize(hidden)
        obs = run.episode.observation()
        decision = plan.decision(
            obs,
            0,
            row["actions"][step],
            np.flatnonzero(obs["mask"][0]),
            None,
            route=True,
            battle=True,
        )
        assert decision and bool(decision.turn) == (step == 28)
        trace = []
        for world, action, _ in Panel(run, decision, 4).tasks():
            branch = world.copy()
            # Follow the same legal continuation past the next hand.
            for _ in range(12):
                if branch.step(action):
                    break
                state = branch.observation()
                trace.append(tuple(v.tobytes() for v in state.values()))
                action = int(np.flatnonzero(state["mask"][0])[-1])
        traces.append(trace)
    assert traces[0] and traces[0] == traces[1]


def test_heart_search_pays_for_a_beam_only_on_winless_turns(monkeypatch):
    monkeypatch.setattr(silent_forecast, "restore", lambda *args: None)
    screens = iter([1, 0, None, 2])
    run = SimpleNamespace(actions=[], heart_search=[], snapshot=lambda: None)
    beam = SimpleNamespace(game=None, nodes=0)

    def choose():
        beam.nodes += 15
        return 3

    beam.choose = choose
    pilot = SimpleNamespace(heart=beam, heart_screen=lambda *args: next(screens), always_deep=False)
    moves = []
    for turn in (1, 1, 2, 2, 3, 4):
        moves.append(Pilot.heart_move(pilot, run, turn, 4, 4))
        run.actions.append(moves[-1])
    assert moves == [4, 4, 3, 3, 4, 4]
    assert [e["step"] for e in run.heart_search] == [0, 2, 4, 5]
    assert [e["nodes"] for e in run.heart_search] == [0, 30, 0, 0]
    assert [e["wins"] for e in run.heart_search] == [1, 0, None, 2]
    pilot.always_deep = True
    assert Pilot.heart_move(pilot, run, 5, 4, 4) == 3
    assert run.heart_search[-1] == {"step": 6, "turn": 5, "wins": None, "nodes": 15}


def test_unavailable_hidden_intent_releases_samples_without_trying_true_roots():
    calls = []

    def roots(slots, seeds, *, strict):
        assert not strict
        calls.append((slots, seeds))
        return np.arange(4), np.array([2])

    game = SimpleNamespace(
        observe=lambda: {"scalars": np.array([[3]])},
        env=SimpleNamespace(pool_roots=roots, pool_clear=lambda: calls.append("clear")),
    )
    pilot = SimpleNamespace(heart=SimpleNamespace(game=game), guard=SimpleNamespace(s={"turn": 0}))
    assert Pilot.heart_screen(pilot, 811, 23, 4) is None
    assert calls == [([0] * 4, Decision(56, 3, (23,), False).seeds(811, 4)), "clear"]


def test_heart_probe_keeps_all_earlier_failures_and_rejects_missing_games():
    config = {"variant": "combined", "trials": 4, "swap": False, "search": {"route": 2}}
    marks = np.zeros((4, 8), bool)
    marks[1, :2] = True
    arm, after, rows = probe_heart(config, marks, [], 777, 13)
    assert arm["counts"]["33"] == 1 and not arm["counts"]["heart_killed"]
    assert arm["search"] == {"route": 2}
    assert np.array_equal(marks, after) and not rows
    marks[2, :-1] = True
    with pytest.raises(ValueError, match="entrances"):
        probe_heart(config, marks, [], 777, 13)


def test_heart_replay_checks_all_turns_and_blocks_unjustified_searches():
    row = next(read(DATA / "heart" / "beam-examples.jsonl.gz"))
    replay([row], Counter())
    with pytest.raises(ValueError, match="Missing or misplaced"):
        replay([dict(row, heart_search=row["heart_search"][1:])], Counter())
    entries = [dict(row["heart_search"][0], wins=1), *row["heart_search"][1:]]
    assert entries[0]["nodes"] > 0
    with pytest.raises(ValueError, match="Unexpected Heart search"):
        replay([dict(row, variant="heart", heart_search=entries)], Counter())


def test_replay_and_evaluation_refuse_mislabeled_or_incomplete_runs():
    row = next(read(DATA / "parents.jsonl.gz"))
    replay([row], Counter())
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay([dict(row, heart_killed=1)], Counter())
    with pytest.raises(ValueError, match="unpaired"):
        validate(row, 123, 0)
    record = dict(row, game_seed=str(eval_seed(123, 0)), seed=123, split="eval", swap=False)
    assert validate(record, 123, 0) == ("control", False, 4)
    with pytest.raises(ValueError, match="unpaired"):
        validate(record, 123, 1)


def test_comparison_separates_heart_reach_from_kill():
    a = np.zeros((3, 8), bool)
    a[1, -2:] = True
    b = a.copy()
    b[1, -1] = False
    b[0, -2] = True
    stats = compare(a, b)
    assert stats["56"]["gain"] == 1
    assert stats["heart_killed"] == {"gain": 0, "loss": 1, "p": 1.0}


def test_interrupt_and_resume_only_runs_missing_blocks(tmp_path, monkeypatch):
    calls = []

    def run(part, *args, **kwargs):
        calls.append(part[0][0])
        if len(calls) == 2:
            raise InterruptedError
        return [
            {"index": i, "game_seed": str(seed), "actions": [1], "decisions": 1} for i, seed in part
        ]

    monkeypatch.setattr(silent_forecast, "play", run)
    args = SimpleNamespace(
        variant="control",
        swap=False,
        trials=4,
        seed=23,
        game=None,
        train=False,
        batch=192,
        output_dir=tmp_path,
        output=None,
    )
    starts = [(i, int(eval_seed(args.seed, i))) for i in range(98000, 100050)]
    with pytest.raises(InterruptedError):
        list(silent_forecast.collect(starts, args))
    rows = list(silent_forecast.collect(starts, args))
    assert calls == [98000, 100048, 100048]
    assert list(recordings([tmp_path])) == rows
    args.swap = True
    with pytest.raises(ValueError, match="Mismatched checkpoint"):
        list(silent_forecast.collect(starts, args))
    args.swap = False
    args.batch = 64
    with pytest.raises(ValueError, match="Mismatched checkpoint"):
        list(silent_forecast.collect(starts, args))


def test_write_failure_keeps_previous_recording(tmp_path):
    path = tmp_path / "runs.gz"
    silent_forecast.write_rows(path, [{"index": 10}])
    with pytest.raises(TypeError):
        silent_forecast.write_rows(path, [{"index": 11}, object()])
    assert list(read(path)) == [{"index": 10}]
    assert list(tmp_path.iterdir()) == [path]


def test_per_start_archive_keeps_only_the_last_milestone(tmp_path):
    a = np.zeros((3, 8), bool)
    a[1, :-1] = True
    a[2, :2] = True
    b = a.copy()
    b[1, -1] = True
    b[2] = False
    arms = {"control": {}, "combined": {}}
    results = {"control": a, "combined": b}
    save_report(tmp_path, 9, 7, 3, arms, results, [{"index": 8}])
    with gzip.open(tmp_path / "milestones.csv.gz", "rt") as f:
        assert f.read().splitlines() == [
            "index,control,combined",
            "7,0,0",
            "8,56,heart_killed",
            "9,33,0",
        ]
    assert list(read(tmp_path / "wins.jsonl.gz")) == [{"index": 8}]
    report = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))
    assert report["paired"] == {"control -> combined": compare(a, b)}
    b[1, -2] = False
    with pytest.raises(ValueError, match="milestones"):
        save_report(tmp_path, 9, 7, 3, arms, results, [])


@pytest.mark.parametrize("folder", ["evaluation", "battle", *HEART_REPORTS])
def test_recount_published_panels_from_paired_starts(folder):
    data = DATA / folder
    report = json.loads((data / "summary.json").read_text(encoding="utf8"))
    first, size = report["start"], report["games"]
    stages = {label: k for k, label in enumerate(["0", *METRICS])}
    with gzip.open(data / "milestones.csv.gz", "rt", encoding="utf8") as f:
        records = csv.reader(f)
        assert next(records) == ["index", *report["arms"]]
        rows = []
        for index, values in zip(range(first, first + size), records, strict=True):
            assert int(values[0]) == index
            rows.append([stages[v] for v in values[1:]])
    matrices = {}
    for col, (name, arm) in zip(np.array(rows).T, report["arms"].items(), strict=True):
        marks = col[:, None] > np.arange(len(METRICS))
        matrices[name] = marks
        assert dict(zip(METRICS, marks.sum(0).tolist(), strict=True)) == arm["counts"]
        assert (np.flatnonzero(marks[:, -1]) + first).tolist() == arm["wins"]
    assert report["paired"] == {
        a + " -> " + b: compare(matrices[a], matrices[b]) for a, b in combinations(matrices, 2)
    }
    wins = list(read(data / "wins.jsonl.gz"))
    expected = [
        (arm["variant"], arm["swap"], i) for arm in report["arms"].values() for i in arm["wins"]
    ]
    assert [(r["variant"], r["swap"], r["index"]) for r in wins] == expected
    assert all(
        r["heart_killed"] and r["keys"] == 3 and r["last_encounter"] == "The Heart" for r in wins
    )


@pytest.mark.parametrize("folder", HEART_REPORTS)
def test_every_published_heart_pair_shares_a_legal_prefix(folder):
    data = DATA / folder
    report = json.loads((data / "summary.json").read_text(encoding="utf8"))
    schema = Runs(1, 2026, character="silent").schema
    with gzip.open(data / "milestones.csv.gz", "rt", encoding="utf8") as f:
        records = list(csv.DictReader(f))
    expected = [
        (name.endswith("-swap"), int(r["index"]))
        for name in report["arms"]
        if name in ("combined", "combined-swap")
        for r in records
        if r[name] in ("56", "heart_killed")
    ]
    candidates = defaultdict(list)
    for (swap, index), pair in zip(expected, read(data / "hearts.jsonl.gz"), strict=True):
        prefixes = []
        for variant, r in zip(("combined", "heart"), pair, strict=True):
            assert validate(r, report["seed"], index) == (variant, swap, 4)
            start, _, win = trace(schema, int(r["game_seed"]), r["actions"], character="silent")
            prefixes.append(r["actions"][:start])
            key = variant + ("-swap" if swap else "")
            assert win == bool(r["heart_killed"]) == (index in report["arms"][key]["wins"])
            if variant == "heart":
                candidates[key].append(r)
        assert prefixes[0] == prefixes[1]
    for key, rows in candidates.items():
        costs = Counter()
        replay(rows, costs)
        for field in ("heart_nodes", "heart_screened", "heart_deep"):
            assert costs[field] == report["arms"][key]["search"][field]


def test_late_diagnostics_include_every_shield_and_spear_entrance():
    data = DATA / "heart"
    with gzip.open(data / "milestones.csv.gz", "rt", encoding="utf8") as f:
        panel = list(csv.DictReader(f))
    expected = [
        (swap, row)
        for swap in (0, 1)
        for row in panel
        if row["combined-swap" if swap else "combined"] in ("55", "56", "heart_killed")
    ]
    with (data / "diagnostics.csv").open(encoding="utf8") as f:
        cases = list(csv.DictReader(f))
    for (swap, row), case in zip(expected, cases, strict=True):
        assert (case["swap"], case["index"]) == (str(swap), row["index"])
        assert parse_seed(case["seed"]) == eval_seed(918460, int(row["index"]))
        suffix = "-swap" if swap else ""
        assert int(case["combined_kill"]) == (row["combined" + suffix] == "heart_killed")
        if row["combined" + suffix] == "55":
            assert not case["entry_samples_won"] and not case["heart_kill"]
        else:
            selected = "combined_kill" if int(case["entry_samples_won"]) else "beam_kill"
            assert case["entry_only_kill"] == case[selected]
            assert int(case["heart_kill"]) == (row["heart" + suffix] == "heart_killed")
    assert sum(int(r["decisions_56"]) for r in cases) == 164
    assert sum(int(r["winless_56"]) for r in cases) == 144
