import csv
import gzip
import json
from collections import Counter, deque
from copy import deepcopy
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from scripts import silent_copilot
from scripts.play_browser import parse_seed
from scripts.silent_forecast import DATA, Run
from scripts.silent_horizon_fit import read
from scripts.silent_reward_endings import alternatives, summarize
from scripts.silent_reward_report import archived, html, preview, report
from scripts.verify_silent_forecast import (
    METRICS,
    check_reward,
    compare,
    compare_offers,
    replay,
    validate,
)
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_rewards import MODES, Reward, RewardPanel, decision

ROOT = DATA.parent / "silent-rewards"
EXAMPLE = ROOT / "example.jsonl.gz"


def line(hp, potions=0, floor=8):
    return {"clear": int(hp > 0), "hp": hp, "floor": floor, "potions": potions, "offers": []}


def test_reward_survival_resources_hp_exceptions_and_all_failures():
    d = Reward(2, (10, 11), ("Dash", "SKIP"), 0, False, "seeded_rewards")
    assert d.select([[line(0)], [line(1)]], 4) == 1
    assert d.select([[line(1)], [line(5)]], 4) == 0
    assert d.select([[line(1)], [line(6)]], 4) == 1
    careful = replace(d, sensitive=True)
    assert careful.select([[line(1)], [line(60)]], 4) == 0
    assert careful.select([[line(60)], [line(1, 1)]], 4) == 1
    assert d.select([[line(0, floor=4)], [line(0, floor=5)]], 4) == 1
    assert d.select([[line(0)], [line(0)]], 4) == 0


def test_challenger_needs_both_confirmation_and_an_overall_margin():
    d = Reward(2, (10, 11, 12), ("Dash", "Bane", "SKIP"), 0, False, "rewards")
    base = [line(20)] * 4
    other = [line(25)] * 2
    assert d.shortlist([base, other, [line(35)] * 2], 2) == [0, 2]
    assert d.select([base, other, [line(35)] * 2 + [line(20)] * 2], 4) == 0
    assert d.select([base, other, [line(26)] * 2 + [line(21)] * 2], 4) == 0
    assert d.select([base, other, [line(35)] * 2 + [line(21)] * 2], 4) == 2
    assert d.select([base[:2], base[:2], base[:2]], 4) == 0
    with pytest.raises(ValueError, match="trials"):
        d.draws(17)


def root(row, mode):
    entry = row["rewards"][1]
    run = Run(row["index"], int(row["game_seed"]), actions=row["actions"][: entry["step"]])
    view = RewardView(Runs(1, 2026, character="silent").schema)
    obs = run.snapshot().observation()
    prior = entry["choices"][entry["prior"]]
    d = decision(obs, 0, view, prior, mode=mode)
    assert d.cards == ("Bouncing Flask", "Quick Slash", "Masterful Stab", "SKIP")
    return run, view, obs, d


def test_sampling_is_public_unless_explicitly_given_hidden_information():
    run, view, obs, d = root(next(read(EXAMPLE)), "rewards")
    actual = run.episode.rng()
    step = len(run.actions)
    public = d.sample(run.episode, step, 0)
    alt = run.episode.copy()
    alt.determinize(123)
    assert public.rng() == d.sample(alt, step, 0).rng()
    assert public.rng() != d.sample(run.episode, step, 1).rng()
    assert public.rng()["cardRng"] != actual["cardRng"]
    cards = replace(d, mode="card_rng").sample(run.episode, step, 0)
    assert cards.rng() == {**public.rng(), "cardRng": actual["cardRng"]}
    blind = replace(d, mode="blind_cards").sample(run.episode, step, 0)
    assert blind.rng() == {**actual, "cardRng": public.rng()["cardRng"]}
    seeded = replace(d, mode="seeded_rewards").sample(run.episode, step, 0)
    assert seeded is not run.episode
    assert seeded.rng() == run.episode.rng() == actual
    for sample in (public, cards, blind, seeded):
        for key, array in sample.observation().items():
            np.testing.assert_array_equal(array, obs[key])
    for key, value in (("ascension", 19), ("final_act", 0), ("obs_overflow", 1), ("floor", 50)):
        altered = {**obs, "scalars": obs["scalars"].copy()}
        altered["scalars"][0, view.s[key]] = value
        assert decision(altered, 0, view, d.actions[0], mode="rewards") is None
    assert decision(obs, 0, view, -1, mode="rewards") is None


def test_shared_world_two_round_pruning_and_only_the_chosen_move_is_resumed():
    run, _, _, d = root(next(read(EXAMPLE)), "rewards")
    panel = RewardPanel(run, d, 4)
    ready = deque()
    tasks = list(panel.tasks())
    assert len(tasks) == 8
    assert len({id(ep) for ep, _, _ in tasks}) == 2
    for _, _, (_, k, j) in reversed(tasks):
        panel.complete(k, j, 8, 1, 40 if k == 3 else 20, 0, ready)
    assert len(ready) == 4
    assert not run.rewards
    for _ in range(4):
        _, _, (_, k, j) = ready.pop()
        assert k in (0, 3) and j in (2, 3)
        panel.complete(k, j, 8, 1, 30 if k == 3 else 20, 0, ready)
    assert ready.popleft() == (run.episode, d.actions[3], run)
    assert not ready
    (entry,) = run.rewards
    check_reward(d, entry, 4)
    assert entry["pick"] == 3
    assert list(map(len, entry["results"])) == [4, 2, 2, 4]
    entry["results"][1].append(line(20))
    with pytest.raises(ValueError, match="pruning"):
        check_reward(d, entry, 4)


def test_real_forecasts_use_future_rewards_and_replay_against_the_actual_trajectory():
    rows = archived([EXAMPLE], 2)
    assert [r["variant"] for r in rows] == ["rewards", "card_rng", "seeded_rewards"]
    data = report(rows)
    assert parse_seed(data["seed"]) == int(rows[0]["game_seed"])
    assert data["focus"] == 1
    assert len({tuple(r["actions"][:33]) for r in rows}) == 1
    assert [r["rewards"][1]["pick"] for r in rows] == [0, 2, 1]
    for row in rows:
        validate(row, 918460, 2)
        e = row["rewards"][1]
        assert e["choices"][e["pick"]] == row["actions"][e["step"]]
        if row["variant"] != "rewards":
            branch = e["results"][e["pick"]][0]
            first = branch["offers"][0]
            assert first[:2] == [4, row["rewards"][2]["cards"]]
            assert first[1][first[2]] == "Poisoned Stab"
            assert branch["floor"] == 8
    assert "__REPORT__" not in html(data)
    assert "</script><script>alert" not in html({"text": "</script><script>alert(1)"})
    with pytest.raises(ValueError, match="distinct"):
        archived([EXAMPLE, EXAMPLE], 2)


def test_winning_line_anticipates_catalyst_and_upgraded_backflip():
    rows = archived([EXAMPLE], 4044)
    winner, public = rows
    assert winner["variant"] == "card_rng" and public["variant"] == "rewards"
    assert winner["heart_killed"] == 1 and winner["hp"] == 13
    assert public["floor"] == 51 and not public["heart_killed"]
    for row in rows:
        validate(row, 918526, 4044)
    data = report(rows)
    assert data["seed"] == "2YQN4WG9KC3WH"
    assert (ROOT / "index.html").read_text(encoding="utf8") == html(data)
    rewards = winner["rewards"]
    first = rewards[data["focus"]]
    assert first["floor"] == 27 and first["cards"][first["pick"]] == "SKIP"
    assert first["cards"][first["prior"]] == "Backflip"
    assert [
        sum(s["clear"] for s in first["results"][k]) for k in (first["prior"], first["pick"])
    ] == [2, 4]
    for floor, taken, later in [(27, "SKIP", "Catalyst"), (47, "Deadly Poison", "Backflip+")]:
        i = next(i for i, e in enumerate(rewards) if e["floor"] == floor)
        e, actual = rewards[i : i + 2]
        assert e["cards"][e["pick"]] == taken
        f, cards, pick = e["results"][e["pick"]][0]["offers"][0]
        assert (f, cards, pick) == (actual["floor"], actual["cards"], actual["pick"])
        assert cards[pick] == later


def test_post_game_comparison_includes_every_alternative_and_checks_the_factual_run():
    winner = next(r for r in read(EXAMPLE) if r["heart_killed"])
    with (ROOT / "endings.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for outcome, (e, k) in zip(rows, alternatives(winner), strict=True):
        assert (int(outcome["step"]), outcome["card"]) == (e["step"], e["cards"][k])
        assert int(outcome["picked"]) == (k == e["pick"])
        assert int(outcome["prior"]) == (k == e["prior"])
        if k == e["pick"]:
            assert [int(outcome[name]) for name in ("end_floor", "hp", "heart_killed")] == [
                57,
                13,
                1,
            ]
    assert [r["card"] for r in rows if r["floor"] == "27" and int(r["heart_killed"])] == ["SKIP"]
    assert all(int(r["heart_killed"]) for r in rows if r["floor"] != "27")
    wrong = dict(winner, index=0)
    with pytest.raises(ValueError, match="intervention"):
        next(summarize(winner, [wrong]))
    first_pick = next(e for e, k in alternatives(winner) if k == e["pick"] == 0)
    with pytest.raises(ValueError, match="reproduce"):
        next(summarize(dict(winner, rewards=[first_pick]), [dict(wrong, hp=0)]))


def test_copilot_preview_does_not_act_and_uses_only_the_committed_prefix():
    row = next(read(EXAMPLE))
    run, _, _, d = root(row, "card_rng")
    log = silent_copilot.initial(20, row["seed"], row["index"], review_rewards=True)
    with pytest.raises(ValueError, match="pending"):
        preview(log, d.mode, 4)
    game = silent_copilot.restore(log)

    class Prefix:
        model_id = "test"

        def suggest(self):
            i = len(log["actions"])
            action = d.actions[d.prior] if i == len(run.actions) else run.actions[i]
            ids = np.flatnonzero(game.observe()["mask"][0]).tolist()
            return action, {a: float(a == action) for a in ids}

    silent_copilot.advance(game, log, Prefix())
    while len(log["actions"]) < len(run.actions):
        reply = silent_copilot.token(log), "ok", "Follow the saved prefix"
        game = silent_copilot.restore(log)
        silent_copilot.advance(game, log, Prefix(), reply)
    assert log["actions"] == run.actions
    assert log["pending"]["reason"] == "card_reward"
    before = deepcopy(log)
    result = preview(log, d.mode, 4)
    assert log == before and result["at"] == silent_copilot.token(before)
    (entry,) = result["rewards"]
    assert result["suggestion"] == d.actions[entry["pick"]]
    assert entry["results"][0][0]["offers"][0][1] == row["rewards"][2]["cards"]
    with pytest.raises(ValueError, match="Invalid reward"):
        silent_copilot.restore(dict(log, automatic_only=True))
    with pytest.raises(ValueError, match="interactive A20"):
        silent_copilot.initial(19, 1, 0, review_rewards=True)


def test_replay_rejects_misplaced_incomplete_and_tampered_rewards():
    row = next(read(EXAMPLE))
    entries = row["rewards"]
    with pytest.raises(ValueError, match="Missing card"):
        replay([dict(row, rewards=entries[1:])], Counter())
    with pytest.raises(ValueError, match="unexpected card"):
        replay([dict(row, rewards=[entries[0], *entries])], Counter())
    with pytest.raises(ValueError, match="unexpected card"):
        replay([dict(row, variant="combined")], Counter())
    entry = entries[0]
    with pytest.raises(ValueError, match="Reward choice"):
        replay([dict(row, rewards=[dict(entry, pick=-1), *entries[1:]])], Counter())
    first = entries[1]["results"][0][0]["offers"][0]
    first[1][0] = "not a card"
    with pytest.raises(ValueError, match="future card"):
        replay([row], Counter())


def test_next_match_never_uses_hindsight_or_counts_unobserved_rewards():
    e = {"floor": 2, "cards": ["Dash", "SKIP"], "pick": 0}
    a = {**line(20), "offers": [[2, ["Dash+", "SKIP"], 0]]}
    b = {**line(20), "offers": [[2, e["cards"], 1]]}
    e["results"] = [[a, b], [b, b]]
    counts = Counter()
    compare_offers([e, e, dict(e, floor=10)], counts)
    assert counts == {"next_predicted": 3, "next_observed": 1, "next_match": 0}


def test_paired_milestones_and_heart_kills_can_be_recounted():
    summary = json.loads((ROOT / "summary.json").read_text())
    with gzip.open(ROOT / "milestones.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["index"]) for r in rows] == list(range(summary["games"]))
    assert list(summary["arms"]) == ["combined", *MODES]
    stages = ["0", *METRICS]
    values = {}
    for name, arm in summary["arms"].items():
        v = np.array([stages.index(r[name]) for r in rows])
        values[name] = v[:, None] > np.arange(len(METRICS))
        counts = dict(zip(METRICS, values[name].sum(0).tolist(), strict=True))
        assert counts == arm["counts"]
        assert np.flatnonzero(values[name][:, -1]).tolist() == arm["wins"]
    for a, b in combinations(values, 2):
        assert compare(values[a], values[b]) == summary["paired"][f"{a} -> {b}"]
    wins = list(read(ROOT / "wins.jsonl.gz"))
    assert [(r["variant"], r["index"]) for r in wins] == [
        (name, i) for name, arm in summary["arms"].items() for i in arm["wins"]
    ]
    if wins:
        replay(wins, Counter())
