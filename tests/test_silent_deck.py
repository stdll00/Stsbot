"""Regression examples from the Silent boss training and evaluation sets."""

import csv
import gzip
import json
from collections import Counter

import pytest

from scripts.silent_deck_cases import profile
from scripts.silent_deck_fit import DATA, fit, panels
from scripts.silent_deck_heart import fight, start_game
from scripts.silent_forecast import Run
from scripts.verify_silent_deck import summarize, triples, verify
from stsbot.a20.environment import Runs
from stsbot.a20.silent_deck import SilentDeck, boss, opening


def offer(*names, held=(), relics=(), floor=24):
    return {
        "names": list(names),
        "choices": list(range(100, 100 + len(names))),
        "up": [0] * len(names),
        "counts": Counter(held),
        "relics": relics,
        "act": 2 if floor > 17 else 1,
        "floor": floor,
    }


def test_paired_boss_training():
    rows = list(panels())
    assert Counter(row["kind"] for row in rows) == {"boss_card": 210, "boss_relic": 211}
    assert sum(len(draw) for row in rows for draw in row["scores"]) == 2956
    assert fit(rows) == json.loads((DATA / "boss.json").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        fit(rows[:1] * 2)
    with pytest.raises(ValueError, match="incomplete"):
        fit([dict(rows[0], scores=rows[0]["scores"][:1])])


def test_poison_and_damage_protection():
    unsupported = offer("Catalyst", "Deadly Poison", "", floor=4)
    edit = opening(unsupported, 100, {})
    assert edit["to"] == "Deadly Poison" and edit["reason"] == "needs_poison"
    assert opening(offer("Catalyst", ""), 100, {})["to"] == "SKIP"
    assert opening(offer("Catalyst", "", held=["Envenom"]), 100, {}) is None
    assert opening(offer("Catalyst", "", relics=["TwistedFunnel"]), 100, {}) is None
    assert opening(unsupported, 240, {}) is None  # Unrelated option, e.g. Singing Bowl
    values = {"Flying Knee": 7}
    for old in ["Footwork", "Acrobatics", "Malaise"]:
        assert opening(offer(old, "Flying Knee", "", floor=2), 100, values) is None
    assert opening(offer("Flying Knee", "", floor=2), 101, values)["reason"] == "early_damage"


def test_discard_payoff_requires_outlets_and_a_pass():
    def pick(card, *held, prior=102):
        return opening(offer(card, "Deflect", "", held=held), prior, {})

    assert pick("Underhanded Strike", "Survivor") is None
    assert pick("Underhanded Strike", "Acrobatics")["outlets"] == ["Acrobatics"]
    assert pick("Underhanded Strike", "Acrobatics", prior=101) is None
    assert pick("Underhanded Strike", "Acrobatics", "Eviscerate") is None
    assert pick("Eviscerate", "Prepared") is None
    assert pick("Eviscerate", "Prepared", "Dagger Throw")["reason"] == "discard_attack"
    assert pick("Eviscerate", "Calculated Gamble")["to"] == "Eviscerate"


@pytest.mark.parametrize(
    ("name", "held", "relics"),
    [
        ("Sozu", ["Venomology"], []),
        ("Velvet Choker", ["Blade Dance"], []),
        ("Velvet Choker", [], ["Kunai"]),
        ("Busted Crown", ["Accuracy"], []),
        ("Snecko Eye", ["Dash", "Predator"], []),
    ],
)
def test_relic_guard(name, held, relics):
    table = json.loads((DATA / "boss.json").read_bytes())["boss_relic"]
    row = offer("Black Star", name, held=held, relics=relics)
    assert boss(row, 100, "boss_relic", table) is None
    ready = offer("Black Star", name, held=["Footwork", "Accuracy", "Dash", "Dash", "Leg Sweep"])
    assert boss(ready, 100, "boss_relic", table)["to"] == name


def test_boss_support_and_protected_choices():
    table = json.loads((DATA / "boss.json").read_bytes())["boss_card"]
    row = offer("", "Venomology", "After Image")
    assert boss(row, 100, "boss_card", table)["to"] == "Venomology"
    assert boss(row, 102, "boss_card", table) is None
    assert boss(dict(row, relics=["Sozu"]), 100, "boss_card", table) is None
    table["Venomology"]["offers"] = 19
    assert boss(row, 100, "boss_card", table) is None


def test_replay_real_deck_edits_and_guards():
    deck = SilentDeck(Runs(1, 2026, character="silent").schema)
    checked = set()
    with gzip.open(DATA / "deck.jsonl.gz", "rt", encoding="utf8") as f:
        for row in map(json.loads, f):
            for edit in row["deck_edits"]:
                if edit["reason"] in checked:
                    continue
                step = edit["step"]
                episode = Run(row["index"], int(row["game_seed"]), row["actions"][:step]).snapshot()
                obs = {k: v[0] for k, v in episode.observation().items()}
                assert dict(step=step, **deck.review(obs, edit["prior"])) == edit
                assert obs["mask"][edit["proposal"]]
                assert deck.review(obs, -1) is None
                for key, value in [("ascension", 19), ("final_act", 0), ("obs_overflow", 1)]:
                    state = obs["scalars"].copy()
                    state[deck.s[key]] = value
                    assert deck.review(dict(obs, scalars=state), edit["prior"]) is None
                checked.add(edit["reason"])
            if len(checked) == 7:
                break
    assert checked == {
        "early_damage",
        "needs_poison",
        "discard_attack",
        "protect_core",
        "upgrade_poison",
        "boss_card",
        "boss_relic",
    }


def test_paired_report_and_actions():
    with (DATA / "paired.csv").open(encoding="utf8") as f:
        rows = [
            {
                k: int(v) if k != "game_seed" and (v.isdigit() or v.startswith("-")) else v or None
                for k, v in item.items()
            }
            for item in csv.DictReader(f)
        ]
    assert len(rows) == 4096
    assert summarize(rows) == json.loads((DATA / "summary.json").read_bytes())
    group = next(triples(DATA))
    assert verify(group) == rows[0]
    group["deck"]["deck_edits"][0]["proposal"] = -1
    with pytest.raises(ValueError, match="Invalid deck edit"):
        verify(group)


def test_heart_decks_and_alternative_lines_replay_from_neow():
    profiles = {
        r["index"]: r
        for r in json.loads((DATA / "act4.json").read_bytes())
        if r["variant"] == "deck" and "heart" in r
    }
    records = json.loads((DATA / "heart.json").read_bytes())
    assert len(profiles) == len(records) == 4
    with gzip.open(DATA / "deck.jsonl.gz", "rt", encoding="utf8") as f:
        rows = {r["index"]: r for r in map(json.loads, f) if r["index"] in profiles}
    schema = Runs(1, 2026, character="silent").schema
    deck = SilentDeck(schema)
    wins = {}
    for record in records:
        index, start = record["index"], record["start"]
        row = rows[index]
        assert profile(row, schema, deck) == profiles[index]
        assert profiles[index]["heart"]["step"] == start and row["heart_killed"] == 0
        for mode in ("public", "recorded"):
            data = record[mode]
            if data is None:
                continue
            result = fight(start_game(row, start), data["line"])
            assert result == {key: data[key] for key in result}
            assert result["result"]["illegal_actions"] == 0
            if result["result"]["heart_killed"]:
                wins[index, mode] = result["result"]["hp"]
    assert wins == {(3023, "recorded"): 11, (3938, "recorded"): 4}
