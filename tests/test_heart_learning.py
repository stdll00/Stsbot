from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.heart_learning import (
    archive,
    audit,
    battles,
    cohorts,
    controls,
    interventions,
    limits,
    public_check,
    release,
    teacher,
    trials,
)
from scripts.heart_learning.files import read, write
from scripts.heart_learning.fit import encode, fit, matrix
from scripts.heart_learning.metrics import exact, gate, relative_to, summarize
from scripts.heart_learning.research import (
    closing_states,
    confirmed_preference,
    diagnose,
    leader,
    learning_parent,
    lesson,
    limit_trial,
    middle_policy,
    preserve_survival,
    propose,
    public_comparison,
    restrict_actions,
    sparse_recovery,
    stalled_search,
    verdict,
    warning_target,
    widen_on_warning,
)
from scripts.heart_learning.trials import commit, run
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_coverage import sources
from stsbot.a20.environment import Runs
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.heart_value import (
    PRIOR,
    TABLES,
    HeartPlayer,
    LearnedBeam,
    Search,
    ValueModel,
    features,
    score,
)
from stsbot.a20.review import restore

SEED = "7959190593377266078"
FROZEN = Path("experiments/heart-learning/records/watcher")


def test_offline_discovery_starts_from_a_loss_without_a_witness():
    battles.setup()
    seed = "5969056645905401039"
    source = records(DATA / "entrances.jsonl.gz")[seed]
    control = records(DATA / "continued.jsonl.gz")[seed]
    entry, _ = battles.battles.entrance(source)
    public = battles.battles.play(entry, None)
    assert not public["stats"]["win"] and public["moves"] == control["continued"]
    example = {"source": source, "reference": public}
    row = encode(teacher.discover((example, None, 72, 2)))
    assert row["wins"]["recorded"] == records(DATA / "expanded.jsonl.gz")[seed]["actions"]
    assert row["labels"][0]["step"] == row["single"]["step"] == 4
    assert row["pairs"] and row["attempts"][0]["nodes"] > 0
    assert audit.check_teacher((source, row)) == len(row["labels"])
    row["pairs"][0][1][0][1] += 1
    with pytest.raises(ValueError, match="pairs changed"):
        audit.check_teacher((source, row))


def test_comparison_uses_previous_public_training_plays_and_never_a_development_seed():
    study = FROZEN / "study"
    history = [read(trials.directory(study, i) / "result.json") for i in range(15)]
    assert trials.comparison_proposal(study, history, "watcher") is None
    later = [*history, *[{"proposal": {}} for _ in range(5)]]
    proposal = trials.comparison_proposal(study, later, "watcher")
    assert proposal["contrast"] == {"earlier": 6, "rounds": [9, 10, 11, 12]}
    assert proposal["parent"] == 14
    assert proposal["evidence"] == {
        "development_gained": 13,
        "development_lost": 12,
        "cached_training_plays": 222,
    }
    assert set(proposal["seeds"]) <= {source["seed"] for _, source in sources()}
    assert trials.comparison_proposal(study, later, "defect") is None
    assert trials.comparison_proposal(study, [*later, {"proposal": proposal}], "watcher") is None
    assert public_comparison(history[6], history[14], {"gained": 13, "lost": 4}, [], ["1"]) is None
    assert trials.no_new_examples(proposal, [{"labels": []}])
    with pytest.raises(ValueError, match="Inconsistent public training history"):
        trials.public_plays(study, [9], 14)
    with pytest.raises(ValueError, match="duplicate"):
        trials.public_plays(study, [9, 9], 6)


def test_public_comparison_requires_a_win_and_a_loss_from_the_same_fight(monkeypatch):
    study = FROZEN / "study"
    seed = "10628799624491957834"
    source = next(src for _, src in sources() if src["seed"] == seed)
    loss = trials.public_plays(study, [3], 2)[seed]
    win = trials.public_plays(study, [12], 6)[seed]
    assert teacher.public_lines(win, loss) == ({"recorded": win["moves"]}, [loss["moves"]])
    assert teacher.public_lines(loss, loss) == teacher.public_lines(win, win) == ({}, [])
    battles.setup()
    winner = read(trials.directory(study, 6) / "model.json")
    monkeypatch.setattr(battles.battles, "play", lambda entry, model: win)
    row = trials.contrast((source, loss, winner))
    assert audit.check_teacher((source, row)) == 1
    assert audit.check_comparison((source, loss, row, None)) == seed
    assert row["single"] is None
    assert trials.teacher_counts([row])["public_comparison"] == {
        "fights": 1,
        "gained": 1,
        "lost": 0,
    }
    with pytest.raises(ValueError, match="Invalid public training"):
        audit.check_comparison((source, win, row, None))
    row["public"]["moves"] = row["public"]["moves"][:-1]
    with pytest.raises(ValueError):
        audit.check_comparison((source, loss, row, None))


def saved_combat(character, source):
    """Reconstruct a training game without the transfer policy or its weights."""
    game = Runs(1, 2026, character=character)
    columns = {c.name: c.offset for c in game.schema["scalars"].columns}
    player = SimpleNamespace(game=game, s=columns)
    entry, moves = battles.Battles.entrance(player, source)
    return player, entry, moves


def test_ironclad_overflow_keeps_the_game_and_uses_the_underlying_policy(monkeypatch):
    source = next(r for r in cohorts.saved("ironclad") if r["seed"] == "12750221585079534577")
    player, entry, moves = saved_combat("ironclad", source)
    monkeypatch.setattr(battles, "battles", player, raising=False)
    observed = []

    def checked(raw, *, limits=False):
        assert not raw["scalars"][:, player.s["obs_overflow"]].any()
        observed.append(len(raw["scalars"]))
        return features(raw, limits=limits)

    monkeypatch.setattr(teacher, "features", checked)
    teacher.inspect_line(entry, moves, False)
    teacher.inspect_line(entry, moves, False, last=True)
    assert len(observed) == 2
    episode = entry.copy()
    for i, move in enumerate(moves):
        obs = {k: v[0] for k, v in episode.observation().items()}
        if obs["scalars"][player.s["obs_overflow"]]:
            break
        assert not episode.step(move)
    else:
        pytest.fail("Missing regression case for overflowing observations")
    assert i == 79 and obs["mask"][move]
    model = ValueModel("ironclad", PRIOR, Search())
    policy = HeartPlayer(player.game, lambda *_: move, model)
    monkeypatch.setattr(policy.beam, "choose", lambda: pytest.fail("applied learned override"))
    assert policy(obs, int(obs["scalars"][player.s["decision_kind"]])) == move
    assert policy.fallback == 1
    saved = iter(moves)
    player.base = lambda *_: next(saved)
    stats = battles.Battles.play(player, entry, None)["stats"]
    assert stats["overflow_calls"] >= 1 and stats["calls"] == len(moves)
    replay(player.game, entry, moves, "overflow", stats, check_overflow=True)
    stats.pop("overflow_calls")
    with pytest.raises(ValueError, match="overflow count"):
        replay(player.game, entry, moves, "overflow", stats, check_overflow=True)


@pytest.mark.parametrize("character", ["ironclad", "silent", "defect"])
def test_character_learner_uses_only_resampled_worlds(character):
    player, entry, _ = saved_combat(character, next(cohorts.saved(character)))
    model = ValueModel(character, PRIOR, Search(width=3, samples=2))
    choices = []
    for seed in (17, 93, 283):
        state = entry.copy()
        state.determinize(seed)
        restore(player.game, state)
        choices.append(LearnedBeam(player.game, model).choose())
        assert player.game.env.pool_live == 0
    assert len(set(choices)) == 1 and choices[0] is not None


def test_ironclad_restricts_learned_search_after_development_regressions():
    first = propose({}, [], set(), 8, character="ironclad")
    dev = summarize([{"seed": "1", "arms": [arm(1, 8), arm(0, 3)]}])
    history = [{"round": 0, "proposal": first, "dev": dev}]
    assert propose({}, history, set(), 8, character="silent") is None
    risk = propose({}, history, set(), 8, character="ironclad")
    assert risk["search"] == {**first["search"], "assist": "risk"}
    assert risk["fixed_state_weights"] and not risk["seeds"]
    history.append({"round": 1, "proposal": risk, "dev": dev})
    strict = propose({}, history, set(), 8, character="ironclad")
    assert strict["search"]["assist"] == "failure" and strict["parent"] == 1
    history.append({"round": 2, "proposal": strict, "dev": dev})
    assert propose({}, history, set(), 8, character="ironclad") is None
    with pytest.raises(ValueError, match="survival assist"):
        ValueModel("defect", PRIOR, Search(assist="risk"))


def test_survival_assist_only_intervenes_on_public_warnings(monkeypatch):
    player, entry, _ = saved_combat("ironclad", next(cohorts.saved("ironclad")))
    obs = {k: v[0] for k, v in entry.observation().items()}
    screen = int(obs["scalars"][player.s["decision_kind"]])
    prior, other = map(int, np.flatnonzero(obs["mask"])[:2])

    class Base:
        def __init__(self):
            self.warning = False
            self.lethal = set()

        def __call__(self, obs, screen):
            return prior

        def candidates(self, state):
            return self.warning

        def failure_if_played(self, move):
            return "DEATH" if move in self.lethal else None

    base = Base()
    model = ValueModel("ironclad", PRIOR, Search(assist="failure"))
    assert ValueModel.load(model.export()).export() == model.export()
    policy = HeartPlayer(player.game, base, model)
    monkeypatch.setattr(policy.beam, "choose", lambda: other)
    assert policy(obs, screen) == prior and policy.failure_checks == 0
    base.warning = True
    assert policy(obs, screen) == prior and policy.assist_calls == 0
    base.lethal.add(prior)
    assert policy(obs, screen) == other and policy.assist_calls == 1
    base.lethal.add(other)
    assert policy(obs, screen) == prior and policy.fallback == 1
    assert policy.failure_checks == 5

    base.warning = False
    base.lethal.clear()
    early = HeartPlayer(player.game, base, ValueModel("ironclad", PRIOR, Search(assist="opening")))
    monkeypatch.setattr(early.beam, "choose", lambda: other)
    obs["scalars"][player.s["runic_dome"]] = 0
    assert early(obs, screen) == other and early.failure_checks == 1
    base.lethal.add(other)
    assert early(obs, screen) == prior and early.fallback == 1
    base.lethal.clear()
    obs["scalars"][player.s["runic_dome"]] = 1
    assert early(obs, screen) == prior
    obs["scalars"][player.s["runic_dome"]] = 0
    obs["scalars"][player.s["turn"]] = 2
    base.warning = True
    assert early(obs, screen) == prior and early.assist_calls == 2

    limited = HeartPlayer(
        player.game, base, ValueModel("ironclad", PRIOR, Search(assist="first_cards"))
    )
    monkeypatch.setattr(limited.beam, "choose", lambda: other)
    assert limited(obs, screen) == prior
    obs["scalars"][player.s["turn"]] = 1
    obs["scalars"][player.s["cards_played_this_turn"]] = 1
    assert limited(obs, screen) == other
    obs["scalars"][player.s["cards_played_this_turn"]] = 2
    assert limited(obs, screen) == prior and limited.assist_calls == 1

    protected = HeartPlayer(
        player.game, base, ValueModel("ironclad", PRIOR, Search(assist="preserve"))
    )
    obs["scalars"][player.s["cards_played_this_turn"]] = 0
    dead = np.array([False])
    finished = np.array([True])

    def simulate(beam):
        best = np.full((1, len(obs["mask"])), -np.inf)
        beam._record(best, np.array([0]), np.array([prior]), np.array([0.0]), finished, dead)
        return other

    monkeypatch.setattr(HeartBeam, "choose", simulate)
    assert protected(obs, screen) == prior and protected.preserved == 1
    dead[0] = True
    assert protected(obs, screen) == other and not protected.beam.surviving
    dead[0] = finished[0] = False
    assert protected(obs, screen) == other and protected.preserved == 1
    assert protected.failure_checks == 2


def test_idle_ironclad_assist_requires_early_training_rescues_before_moving_earlier():
    train = {
        str(i): {
            "search": {
                "single": {"win": True},
                "labels": [{"from": "recorded", "turn": turn, "step": 1 + i % 2}],
            }
        }
        for i, turn in enumerate([1, 1, 1, 4, 4, 6, 6, 8])
    }
    history = []
    for i in range(3):
        proposal = propose(train, history, set(), 8, character="ironclad")
        dev = {
            "net": -1 if i < 2 else 0,
            "gained": int(i == 0),
            "lost": 2 - i,
            "candidate": {"nodes": 2 - i, "assist_calls": 2 - i},
        }
        history.append({"round": i, "proposal": proposal, "dev": dev})
    early = propose(train, history, set(), 8, character="ironclad")
    assert early["evidence"]["first_turn_rescues"] == 3
    assert early["evidence"]["training_rescues"] == 8
    assert early["search"]["assist"] == "opening"
    assert early["fixed_state_weights"] and early["parent"] == 2
    assert leader(history)["round"] == 2
    assert learning_parent(history)["round"] == 1
    opening_dev = {
        "entrances": 10,
        "gained": 1,
        "lost": 2,
        "candidate": {"assist_calls": 25, "nodes": 100},
    }
    later = [*history, {"round": 3, "proposal": early, "dev": opening_dev}]
    limited = preserve_survival(train, later)
    assert limited["search"]["assist"] == "first_cards"
    assert limited["evidence"]["training_steps"] == [1, 1, 2]
    tied = {**opening_dev, "lost": 1}
    restricted = [*later, {"round": 4, "proposal": limited, "dev": tied}]
    assert preserve_survival(train, restricted)["search"]["assist"] == "preserve"
    tied["lost"] = 0
    assert preserve_survival(train, restricted) is None
    opening_dev["candidate"]["assist_calls"] = 20
    assert preserve_survival(train, later) is None
    opening_dev["candidate"]["assist_calls"] = 25
    train["0"]["search"]["labels"][0]["step"] = 3
    assert preserve_survival(train, later) is None
    history[-1]["dev"]["candidate"]["assist_calls"] = 1
    assert learning_parent(history)["round"] == 2
    assert preserve_survival(train, history) is None
    history[-1]["dev"]["candidate"]["assist_calls"] = 0
    train["0"]["search"]["labels"][0]["turn"] = 6
    assert preserve_survival(train, history) is None
    assert preserve_survival({}, history) is None


def test_replay_alone_is_not_proof_of_a_public_continuation():
    battles.setup()
    base = FROZEN / "study/rounds"
    parent = read(base / "000/model.json")
    rows = read(base / "001/teacher.jsonl.gz")
    row = next(r for r in rows if r["seed"] == "8790190048380725539")
    source = records(DATA / "entrances.jsonl.gz")[row["seed"]]
    assert row["single"]["win"] and row["single"]["step"] == 9
    assert audit.check_intervention((source, row, parent)) == row["seed"]
    case = {"source": source, "reference": row["public"], "wins": {"old": row["wins"]["recorded"]}}
    checked = encode(teacher.confirm((case, parent)))
    assert checked["single"]["moves"] == row["single"]["moves"]
    assert checked["labels"] == row["labels"] and checked["single"]["win"]
    assert audit.check_intervention((source, checked, parent)) == row["seed"]
    (task,) = teacher.action_jobs(
        {row["seed"]: {"source": source}}, [checked], {"verified_actions": True}
    )
    archived = {"method": "archive", "seed": row["seed"]}
    from_collection = teacher.action_jobs(
        {row["seed"]: {"source": source, "search": checked}},
        [archived],
        {"verified_actions": True},
    )
    assert from_collection == [task]
    choice = teacher.compare_choices((*task, parent, parent))
    assert choice["arms"][0] == choice["arms"][1]
    assert choice["arms"][0]["action"] == choice["label"]["actions"][0]
    assert teacher.choice_stats([choice])["parent"]["took_alternative"] == 0
    row["single"]["moves"].pop()
    with pytest.raises(ValueError, match="public continuation"):
        audit.check_intervention((source, row, parent))


def test_sparse_silent_recovery_checks_losing_probes_and_the_public_continuation(monkeypatch):
    from scripts.heart_learning import trials
    from stsbot.a20 import heart

    def stable_actor(obs, screen):
        # The two Expertise slots on turn 11 have identical model inputs. Different
        # CPU kernels can give the later slot a one-ULP lead and change the loss.
        # Fix the test actor's tie rule without relaxing the live replay audit.
        x = heart.encoder({k: v[None] for k, v in obs.items()})
        scores = heart.model(x)[0][0]
        best = scores.argmax()
        same = (x.ids[0] == x.ids[0, best]).all(1) & (x.moves[0] == x.moves[0, best]).all(1)
        first = same.nonzero()[0, 0]
        assert scores[first].isclose(scores[best])
        return int(x.actions[0, first])

    player = battles.Battles("silent")
    monkeypatch.setattr(battles, "battles", player, raising=False)
    monkeypatch.setattr(player, "base", stable_actor)
    source = next(r for r in cohorts.saved("silent") if r["seed"] == "15079199602894467684")
    case = cohorts.harvest(source)
    assert not case["reference"]["stats"]["win"]
    recorded = read(FROZEN.parent / "silent/train/reference.jsonl.gz")
    control = next(r for r in recorded if r["source"]["seed"] == source["seed"])
    assert case["reference"]["moves"] == control["reference"]["moves"]
    train = {source["seed"]: case}
    history = [
        {
            "round": i,
            "proposal": {"search": Search().export()},
            "dev": {"net": 0, "candidate": {"nodes": 100}},
            "discoveries": 0,
            "single_changes": 0,
        }
        for i in range(3)
    ]
    assert sparse_recovery(train, history[:2], 8, "silent") is None
    proposal = sparse_recovery(train, history, 8, "silent")
    assert proposal["seeds"] == list(train) and trials.checks_choices(proposal)
    enough = [*history[:2], dict(history[2], single_changes=6)]
    assert not sparse_recovery(train, enough, 8, "silent")
    assert sparse_recovery(train, [*history[:2], dict(history[2], single_changes=5)], 8, "silent")
    assert not sparse_recovery(train, history + [{"proposal": proposal}], 8, "silent")
    limit = proposal["substitution_limit"]
    row = trials.sweep((case, limit))
    assert trials.teacher_counts([row])["substitutions"] == 5
    assert row["single"]["win"] and row["labels"][0]["alternative"] == "Expertise"
    stored = read(FROZEN.parent / "silent/study/rounds/003/teacher.jsonl.gz")
    rescue = next(r for r in stored if r["seed"] == source["seed"])
    assert row["single"]["moves"] == rescue["single"]["moves"]
    assert audit.check_teacher((source, row)) == 1
    assert audit.check_sweep((case, row, limit, True)) == 5
    assert audit.check_intervention((source, row, None)) == source["seed"]
    assert len(trials.choice_jobs(train, [row], None, None)) == 1
    partial = trials.sweep((case, 3))
    assert not partial["wins"] and not partial["single"]
    assert audit.check_sweep((case, partial, 3, False)) == 3
    with pytest.raises(ValueError, match="Incomplete"):
        audit.check_sweep((case, dict(partial, attempts=partial["attempts"][:2]), 3, False))
    row["attempts"][0]["step"] += 1
    with pytest.raises(ValueError, match="one-move"):
        audit.check_sweep((case, row, limit, False))


def test_two_silent_choices_at_forced_prefixes_are_not_a_natural_win(tmp_path):
    root = FROZEN.parent / "silent"
    cycle = root / "cycles/002"
    frozen = read(cycle / "selection.json")
    train = {r["source"]["seed"]: r for r in read(root / "train/reference.jsonl.gz")}
    saved = cycle / "interventions"
    rows = interventions.verify(root / "study", train, frozen, saved)
    row = next(r for r in rows if "second" in r["fork"])
    first = row["fork"]
    second = first["second"]
    assert first["seed"] == "332020238992209731"
    assert (first["step"], second["step"]) == (8, 66)
    assert second["prefix"][:8] == [*first["prefix"], first["actions"][1]]
    for arm in row["arms"]:
        assert arm["chose_alternative"] and arm["second"]["chose_alternative"]
        assert not arm["reached"] and not arm["second"]["reached"]
        assert not arm["full"]["stats"]["win"]
    for name in ("binding.json", "retention.jsonl.gz"):
        write(tmp_path / "002/interventions" / name, read(saved / name))
    reused = interventions.evaluate(
        root / "study", train, dict(frozen, attempt=3), tmp_path / "003/interventions", 1
    )
    assert reused == rows
    write(tmp_path / "binding.json", read(saved / "binding.json"))
    row["arms"][1]["second"]["reached"] = True
    write(tmp_path / "retention.jsonl.gz", rows)
    with pytest.raises(ValueError, match="Different public prefix"):
        interventions.verify(root / "study", train, frozen, tmp_path)


def test_refill_recovers_only_untested_late_fights_and_reuses_empty_sweeps():
    from scripts.heart_learning import trials

    def case(turn):
        return {
            "reference": {"stats": {"win": False, "end_turn": turn}},
            "status": "open",
            "wins": {},
            "losses": [[0]],
        }

    parent = {
        "round": 0,
        "dev": {"net": 1, "candidate": {"nodes": 20}},
        "proposal": {"search": Search().export(), "focus": None, "penalty": 1.0},
        "single_changes": 0,
        "discoveries": 0,
    }
    history = [parent, parent, parent]
    train = {"old": case(7)}
    first = sparse_recovery(train, history, 8, "defect")
    history.append(dict(parent, proposal=first))
    train.update(early=case(3), late=case(6))
    assert sparse_recovery(train, history, 8, "defect") is None
    history.append(dict(parent, proposal={"supply": {"split": "train"}}))
    extra = sparse_recovery(train, history, 8, "defect")
    assert extra["seeds"] == ["late"] and extra["search"] == parent["proposal"]["search"]
    assert trials.no_new_examples(extra, [{"labels": []}])
    assert not trials.no_new_examples(extra, [{"labels": [{"turn": 6}]}])
    history.append(dict(parent, proposal=extra))
    assert sparse_recovery(train, history, 8, "defect") is None


def test_follow_up_keeps_both_substitutions_and_checks_the_intervening_policy(monkeypatch):
    from scripts.heart_learning import trials
    from scripts.heart_learning.research import extend_survivors

    class Position:
        def __init__(self):
            self.moves = []

        def copy(self):
            return deepcopy(self)

        def observation(self):
            state = np.zeros((1, 68), dtype=int)
            state[0, 9] = len(self.moves) + 1
            return {
                "scalars": state,
                "monsters": np.full((1, 1, 4), 100),
                "mask": np.ones((1, 2), dtype=bool),
            }

        def step(self, move):
            self.moves.append(move)
            return len(self.moves) == 3 + self.moves[0]

    def play(state, model):
        assert model is None
        n = 3 + int(bool(state.moves and state.moves[0])) - len(state.moves)
        return {"moves": [0] * n, "stats": {"calls": n, "nodes": 0, "seconds": 0}}

    winning = [1, 0, 0, 1]

    def replay(game, entry, moves, label):
        assert len(moves) == 3 + moves[0]
        return moves == winning, {}

    player = SimpleNamespace(game=None, entrance=lambda source: (Position(), []), play=play)
    monkeypatch.setattr(battles, "battles", player, raising=False)
    monkeypatch.setattr(teacher, "replay", replay)
    monkeypatch.setattr(audit, "replay", replay)
    monkeypatch.setattr(teacher, "labels", lambda e, wins, losses: (list(wins), []))
    case = {
        "source": {"seed": "111"},
        "reference": {"moves": [0, 0, 0], "stats": {"win": False, "end_turn": 3}},
    }
    first = {"moves": [1, 0, 0, 0], "step": 1, "turn": 1, "cost": {"end_turn": 4}}
    previous = {"attempts": [first], "wins": {}}
    parent = {
        "round": 3,
        "proposal": {
            "substitution_limit": 8,
            "search": Search().export(),
            "focus": None,
            "penalty": 1,
        },
    }
    assert extend_survivors(parent, {}) is None
    proposal = extend_survivors(parent, {"111": 1})
    assert proposal["follow_round"] == 3
    assert not extend_survivors(dict(parent, proposal=proposal), {"111": 1})
    row = trials.sweep((case, 8, previous))
    assert row["single"] is None and row["double"]["moves"] == [1, 0, 0, 1]
    assert row["losses"] == [[0, 0, 0], [1, 0, 0, 0]]
    assert trials.teacher_counts([row])["double_changes"] == 1
    assert trials.teacher_counts([row])["single_changes"] == 0
    assert not trials.no_new_examples(proposal, [row])
    assert trials.no_new_examples(proposal, [{"labels": []}])
    assert audit.check_sweep((case, row, 8, True, previous)) == 1
    first["moves"][2] = 1
    with pytest.raises(ValueError, match="continuations"):
        audit.check_sweep((case, row, 8, True, previous))
    first["moves"][2] = 0
    winning[:] = [1, 0, 1, 0]
    exhausted = trials.sweep((case, 1, previous))
    assert exhausted["double"] is None
    assert [a["step"] for a in exhausted["attempts"]] == [4]
    continued = trials.sweep((case, 1, previous, exhausted))
    assert continued["double"]["moves"] == winning
    assert continued["followup"]["skipped"] == 1
    assert [a["step"] for a in continued["attempts"]] == [3]
    assert audit.check_sweep((case, continued, 1, True, previous, exhausted)) == 1
    with pytest.raises(ValueError, match="exhausted"):
        trials.sweep((case, 1, previous, dict(exhausted, wins={"recorded": winning})))
    exhausted["attempts"][0]["action"] = 0
    with pytest.raises(ValueError, match="Previously tested"):
        audit.check_sweep((case, continued, 1, True, previous, exhausted))


def test_earlier_second_change_uses_new_failure_evidence_once(tmp_path):
    from scripts.heart_learning.files import digest

    history = []
    for i, hp in enumerate((76, 405, 413, 567)):
        first = {"seed": str(i), "attempts": []}
        trial = {
            "seed": str(i),
            "attempts": [{"step": 3}],
            "followup": {"step": 1, "boss_before_last": hp},
            "double": None,
            "substitution_limit": 1,
        }
        rows = [trial]
        if i == 0:
            rows.append(dict(trial, seed="won", double={"win": 1}))
        for follow, examples in enumerate(([first], rows)):
            index = len(history)
            folder = trials.directory(tmp_path, index)
            write(folder / "teacher.jsonl.gz", examples)
            history.append(
                {
                    "round": index,
                    "teacher": digest(examples),
                    "proposal": {
                        "search": {},
                        "focus": None,
                        "penalty": 1,
                        **({"follow_round": index - 1} if follow else {}),
                    },
                    "double_changes": int(index == 1),
                    "substitutions": 1,
                    "dev": {
                        "net": 0,
                        "candidate": {"kills": 0, "nodes": 20},
                        "incumbent": {"kills": 0},
                    },
                }
            )
    assert trials.earlier_substitutions(tmp_path, history[:-1], "silent") is None
    assert trials.earlier_substitutions(tmp_path, history, "watcher") is None
    proposal = trials.earlier_substitutions(tmp_path, history, "silent")
    assert proposal["seeds"] == ["0"]
    assert proposal["follow_round"] == 0 and proposal["continue_sweep"] == 1
    assert proposal["evidence"]["stalled"] == [3, 5, 7]
    old, tried = trials.prior_probes(tmp_path, proposal)["0"]
    assert old["attempts"] == [] and tried["attempts"] == [{"step": 3}]
    repeated = dict(history[-1], round=8, proposal=proposal)
    assert trials.earlier_substitutions(tmp_path, [*history, repeated], "silent") is None
    history[1]["double_changes"] = 0
    assert trials.earlier_substitutions(tmp_path, history, "silent") is None


def test_frozen_model_is_invariant_to_hidden_shuffles_at_the_six_interventions():
    battles.setup()
    game = battles.battles.game
    cases = {r["seed"]: r for _, r in sources()}
    frozen = read(FROZEN / "cycles/001/selection.json")
    model = ValueModel.load(frozen["models"][1])
    checked = set()
    for i in range(frozen["through"]):
        rows = read(FROZEN / f"study/rounds/{i:03d}/teacher.jsonl.gz")
        for row in rows:
            if not (row.get("single") and row["single"]["win"]):
                continue
            entry, _ = battles.battles.entrance(cases[row["seed"]])
            state = teacher.branch(entry, row["losses"][0], row["single"]["step"] - 1)
            choices = []
            for seed in (41, 89, 271):
                copy = state.copy()
                copy.determinize(seed)
                restore(game, copy)
                choices.append(LearnedBeam(game, model).choose())
                assert game.env.pool_live == 0
            assert len(set(choices)) == 1 and choices[0] is not None
            checked.add(row["seed"])
    assert len(checked) == 6


def test_recorded_fork_evaluation_distinguishes_forced_prefix_and_live_play(tmp_path):
    study = FROZEN / "study"
    folder = FROZEN / "cycles/001"
    train = {r["seed"]: {"source": r} for _, r in sources()}
    frozen = read(folder / "selection.json")
    stored = folder / "interventions"
    rows = interventions.verify(study, train, frozen, stored)
    assert [sum(r["arms"][i]["chose_alternative"] for r in rows) for i in (0, 1)] == [1, 1]
    assert [sum(r["arms"][i]["full"]["stats"]["win"] for r in rows) for i in (0, 1)] == [2, 4]
    assert all(arm["reached"] == (arm["after_prefix"] is None) for r in rows for arm in r["arms"])
    write(tmp_path / "binding.json", read(stored / "binding.json"))
    rows[0]["arms"][1]["chose_alternative"] = not rows[0]["arms"][1]["chose_alternative"]
    write(tmp_path / "retention.jsonl.gz", rows)
    with pytest.raises(ValueError, match="Different choice"):
        interventions.verify(study, train, frozen, tmp_path)


def test_stalled_action_learning_requests_only_verified_contrasts(case):
    study = FROZEN / "study/rounds"
    history = [read(study / f"{i:03d}/result.json") for i in range(9)]
    rows = [r for i in range(9) for r in read(study / f"{i:03d}/teacher.jsonl.gz")]
    train = {r["seed"]: {"source": r} for _, r in sources()}
    assert confirmed_preference(train, history, 8) is None
    while len(history) < 12:
        history.append(dict(history[0], round=len(history), single_changes=0))
    choice = confirmed_preference({SEED: case}, history, 8)
    assert choice["parent"] == 6 and choice["seeds"] == [SEED]
    assert choice["evidence"] == {"prior_single_wins": 6, "best_action_gain": 0}
    jobs = teacher.action_jobs(train, rows, choice)
    assert len(jobs) == 6
    assert all(len(r["labels"]) == 1 and r["single"]["win"] for _, r in jobs)
    assert confirmed_preference({}, history + [{"proposal": choice}], 8) is None
    history[7] = dict(history[7], incremental_kills=2)
    assert confirmed_preference({SEED: case}, history, 8) is None


@pytest.fixture(scope="module")
def case():
    battles.setup()
    source = records(DATA / "entrances.jsonl.gz")[SEED]
    reference = records(DATA / "continued.jsonl.gz")[SEED]
    victory = records(DATA / "resources.jsonl.gz")[SEED]["actions"]
    return {
        "source": source,
        "reference": {"moves": reference["continued"], "stats": reference["stats"]["continued"]},
        "status": "win",
        "wins": {"resources": victory},
        "losses": [reference["continued"]],
    }


def test_single_worker_uses_current_process_and_reproduces_recorded_public_play(case):
    import os

    with battles.executor(1, "watcher") as pool:
        assert pool.submit(os.getpid).result() == os.getpid()
        (result,) = pool.map(battles.compare, [(case["source"], [None])])
    assert result["seed"] == case["source"]["seed"]
    assert result["arms"][0]["moves"] == case["reference"]["moves"]
    assert not result["arms"][0]["stats"]["win"]
    assert not battles.battles.game.env.pool_live


def test_replay_labels_and_fit_a_real_watcher_loss(case):
    row = encode(teacher.archive_example(case))
    (decision,) = row["labels"]
    assert (decision["step"], decision["prior"], decision["alternative"]) == (
        1,
        "Scrawl+",
        "Consecrate+",
    )
    assert row["pairs"] and row["seed"] == SEED
    _, weight = matrix([row, row], None)
    assert weight.sum() == pytest.approx(1)
    model, report = fit([row], "watcher", Search())
    assert report["loss"] < report["initial_loss"]
    assert not np.array_equal(model.weights, PRIOR)
    record = model.export()
    assert set(record) == {"character", "version", "weights", "search"}
    assert ValueModel.load(record).export() == record
    with pytest.raises(ValueError, match="Teacher label"):
        teacher.archive_example({**case, "wins": {"invalid": case["losses"][0]}})
    with pytest.raises(ValueError, match="matched"):
        fit([], "watcher", Search())


def test_two_rankings_train_on_disjoint_fights_and_must_both_improve():
    from scripts.heart_learning.fit import compare_targets
    from scripts.heart_learning.research import separate_targets, split_source

    def observations(sign):
        return [{"seed": str(i), "pairs": [[2, [[0, sign * 25]]]]} for i in range(10)]

    starts, ends = observations(1), observations(-1)
    assert compare_targets(starts, ends[:1]) is None
    scores = compare_targets(starts, ends)
    assert scores["fights"] == 10 and scores["folds"] == 5
    assert compare_targets(starts[::-1], ends[::-1]) == scores
    source = {
        "round": 0,
        "ending_pairs": 10,
        "proposal": {"search": Search().export(), "endings": True},
        "dev": {"net": 1, "candidate": {"nodes": 44}},
        "incremental_kills": 1,
    }
    more = dict(source, ending_pairs=0, incremental_kills=0)
    history = [source, more, more, more]
    assert split_source(history[:3], "watcher") is None
    assert split_source(history, "defect") is None
    assert split_source(history, "watcher") == source
    proposal = separate_targets(history, source, scores)
    assert proposal["split_values"] and proposal["parent"] == 0
    assert not split_source([*history, dict(more, proposal=proposal)], "watcher")
    scores["starts"]["separate"] = scores["starts"]["pooled"]
    assert separate_targets(history, source, scores) is None


def test_shared_weights_use_only_training_pairs_and_reproduce_the_negative_result():
    from scripts.heart_learning.transfer import report

    result = report()
    assert read(FROZEN.parent.parent / "transfer.json") == result
    silent = result["silent"]["combined"]
    defect = result["defect"]["starts"]
    assert len(silent["prior"]["fights"]) == 3
    assert len(defect["prior"]["fights"]) == 2
    for name in ("watcher", "ironclad", "average"):
        assert silent[name]["accuracy"] < silent["prior"]["accuracy"]
        assert defect[name]["accuracy"] == defect["prior"]["accuracy"]


def test_regularization_requires_consistent_gain_across_fights_and_unchanged_search():
    from scripts.heart_learning.fit import compare_penalties
    from scripts.heart_learning.research import regularization_trial

    rows = [{"seed": str(i), "pairs": [[2, [[0, 25]]]]} for i in range(10)]
    with pytest.raises(ValueError, match="distinct training"):
        compare_penalties(rows[:4] * 8)
    with pytest.raises(ValueError, match="pooled"):
        fit(rows, "watcher", Search(), study_penalty=True, focus="middle")
    parent = {
        "round": 0,
        "proposal": {"search": Search().export(), "endings": True},
        "dev": {"net": 5, "candidate": {"nodes": 125}},
        "training": {"fights": 10},
    }
    certified = {
        "round": 1,
        "proposal": {"certify": True},
        "new_pairs": 8,
        "rechecked": 4,
    }
    assert regularization_trial([parent]) is None
    assert regularization_trial([parent, dict(certified, new_pairs=0)]) is None
    proposal = regularization_trial([parent, certified])
    assert proposal["study_penalty"] and proposal["parent"] == 0
    fixed = dict(parent, training={"fixed_state_weights": True}, round=1)
    fixed["dev"] = {"net": 6, "candidate": {"nodes": 150}}
    assert regularization_trial([parent, fixed, certified])["parent"] == 1
    _, stats = fit(rows + rows[:2], "watcher", Search(), study_penalty=True)
    scan = stats["regularization"]
    assert (scan["fights"], scan["folds"], scan["pairs"]) == (10, 5, 12)
    assert scan["choices"] == compare_penalties(rows[::-1])["choices"]
    trial = {"round": 2, "proposal": proposal, "training": stats}
    follow = regularization_trial([parent, certified, trial])
    assert follow["parent"] == 2 and follow["search"] == parent["proposal"]["search"]
    assert follow["penalty"] == 0.01 and not follow["seeds"]
    assert regularization_trial([trial, {"proposal": follow}]) is None
    for option in scan["choices"]:
        if option["penalty"] == 0.01:
            option["accuracy"] = 0
        elif option["penalty"] != 1:
            option["fold_losses"][0] = 100
    assert regularization_trial([parent, certified, trial]) is None


def test_turn_effects_require_five_folds_and_a_matching_search():
    from scripts.heart_learning.research import inherited, turn_trial

    # A positive difference on turn 1 reverses on turn 9 in every fight.
    rows = [{"seed": str(i), "pairs": [[1, [[0, 40]]], [9, [[0, -40]]]]} for i in range(10)]
    search = Search()
    _, stats = fit(rows, "watcher", search, study_penalty=True)
    evidence = stats["turn_comparison"]
    assert evidence["before"]["accuracy"] == 0.5 and evidence["after"]["accuracy"] == 1
    assert evidence["before"]["penalty"] == evidence["after"]["penalty"]
    prior = {
        "search": search.export(),
        "penalty": evidence["before"]["penalty"],
        "study_penalty": True,
        "endings": True,
        "seeds": [],
        "focus": None,
    }
    trial = {"round": 0, "proposal": prior, "training": stats}
    follow = turn_trial([trial])
    assert follow["turns"] and follow["parent"] == 0 and follow["search"] == prior["search"]
    assert inherited(follow) == {"turns": True, "endings": True}
    assert turn_trial([trial, {"proposal": follow}]) is None
    assert turn_trial([trial, {"proposal": {"stance_coverage": {}}}]) == follow
    assert turn_trial([trial, {"proposal": dict(prior, study_penalty=False, seeds=[10])}]) is None
    evidence["after"]["accuracy"] = 0.4
    assert turn_trial([trial]) is None
    evidence["after"]["accuracy"] = 1.0
    evidence["after"]["fold_losses"][0] = evidence["before"]["fold_losses"][0]
    assert turn_trial([trial]) is None


def test_turn_weights_match_training_at_public_children_and_reset_in_control(case):
    from stsbot.a20.heart_value import POWER, turn_position

    row = encode(teacher.archive_example(case))
    search = Search(width=3, samples=2)
    model, report = fit([row], "watcher", search, turns=True)
    assert report["pairs"] == len(row["pairs"]) > 0
    assert model.turn_weights.shape == (POWER,) and np.any(model.turn_weights)
    record = model.export()
    assert record["version"] == 4 and ValueModel.load(record).export() == record
    assert fit([], "watcher", search, parent=model, fixed=True)[0].export() == record
    with pytest.raises(ValueError, match="Unknown Heart"):
        ValueModel.load(dict(record, version=1))
    with pytest.raises(ValueError, match="Unknown Heart"):
        ValueModel.load(dict(record, turn_weights={"seed": 10}))
    with pytest.raises(ValueError, match="turn-dependent"):
        ValueModel.load(dict(record, turn_weights={"hp": np.nan}))
    with pytest.raises(ValueError, match="pooled"):
        fit([row], "watcher", search, turns=True, partial_rows=[row])
    control = ValueModel.load(controls.untrained(record))
    np.testing.assert_array_equal(control.weights, PRIOR)
    np.testing.assert_array_equal(control.turn_weights, np.zeros(POWER))
    player = battles.battles
    entry, _ = player.entrance(case["source"])
    turns = np.array([1, 3, 5, 9, 25])
    raw = {k: np.repeat(v, len(turns), axis=0) for k, v in entry.observation().items()}
    raw["scalars"][:, 9] = turns
    np.testing.assert_allclose(turn_position(turns), [-1, -0.5, 0, 1, 1])
    base = ValueModel("watcher", model.weights, search)
    actual = LearnedBeam(player.game, model)._values(raw)
    original = LearnedBeam(player.game, base)._values(raw)
    contrast = [[i, v] for i, v in enumerate(features(raw)[0]) if v]
    mat, _ = matrix([{"seed": 12, "pairs": [[t, contrast] for t in turns]}], None, turns=True)
    delta = (mat[:, -POWER:] @ model.turn_weights) * search.blend
    for i in range(2):
        np.testing.assert_allclose(actual[i] - original[i], delta, atol=1e-9)
    assert not np.any(actual[2] - original[2])
    actions = []
    for seed in (14, 29, 45):
        state = entry.copy()
        state.determinize(seed)
        restore(player.game, state)
        actions.append(LearnedBeam(player.game, model).choose())
        assert not player.game.env.pool_live
    assert len(set(actions)) == 1 and actions[0] is not None


def test_public_margins_use_existing_training_pairs_and_live_observations(case):
    from stsbot.a20.heart_limits import SCALES, margins

    row = encode(teacher.archive_example(case))
    ending = teacher.ending_pairs((case["source"], row))
    record = limits.contrasts((case["source"], row, ending))
    rows = limits.attach([row], [ending], [record])
    search = Search(width=3, samples=2)
    model, report = fit(rows, "watcher", search, turns=True, limits=True)
    assert report["pairs"] == len(row["pairs"]) + len(ending["pairs"])
    assert np.any(model.limit_weights)
    saved = model.export()
    assert saved["version"] == 5 and ValueModel.load(saved).export() == saved
    assert fit([], "watcher", search, parent=model, fixed=True)[0].export() == saved
    control = ValueModel.load(controls.untrained(saved))
    np.testing.assert_array_equal(control.limit_weights, np.zeros(len(SCALES)))
    with pytest.raises(ValueError, match="Unknown Heart"):
        ValueModel.load(dict(saved, turn_weights=None))
    with pytest.raises(ValueError, match="Unknown Heart"):
        ValueModel.load(dict(saved, limit_weights={"seed": 1}))
    with pytest.raises(ValueError, match="Invalid public margin"):
        ValueModel.load(dict(saved, limit_weights={"margin": np.nan}))
    with pytest.raises(ValueError, match="turn-dependent Watcher"):
        fit(rows, "watcher", search, limits=True)
    with pytest.raises(ValueError, match="Misaligned"):
        limits.attach([row], [ending], [dict(record, starts=[])])
    changed = deepcopy(row)
    changed["pairs"][0][1][0][1] += 1
    with pytest.raises(ValueError, match="Different public state"):
        limits.contrasts((case["source"], changed, ending))

    player = battles.battles
    entry, _ = player.entrance(case["source"])
    obs = entry.observation()
    values = LearnedBeam(player.game, model)._values(obs)
    base = LearnedBeam(player.game, replace(model, limit_weights=None))._values(obs)
    delta = margins(obs) @ model.limit_weights * search.blend
    for i in range(2):
        np.testing.assert_allclose(values[i] - base[i], delta, atol=1e-9)
    np.testing.assert_array_equal(values[2], base[2])
    np.testing.assert_array_equal(features(obs, limits=True)[:, -len(SCALES) :], margins(obs))
    actions = []
    for seed in (14, 29, 45):
        state = entry.copy()
        state.determinize(seed)
        restore(player.game, state)
        actions.append(LearnedBeam(player.game, model).choose())
        assert not player.game.env.pool_live
    assert len(set(actions)) == 1 and actions[0] is not None


def test_margins_ignore_hidden_cards_and_unavailable_intents(case):
    from stsbot.a20.heart_limits import margins

    entry, _ = battles.battles.entrance(case["source"])
    obs = {k: np.repeat(v, 3, axis=0) for k, v in entry.observation().items()}
    state = obs["scalars"]
    state[:, [17, 31]] = 0
    state[1, 17] = state[2, 31] = 1
    state[:, 67] = 0
    before = margins(obs)
    obs["cards"][:, 10:] = 1
    np.testing.assert_array_equal(margins(obs), before)
    state[:, 67] = 999
    after = margins(obs)
    assert after[0, 0] and not before[0, 0]
    np.testing.assert_array_equal(after[1:], before[1:])
    assert not after[1:, :5].any()


def test_margin_proposal_requires_both_roles_and_every_fold():
    from stsbot.a20.heart_limits import SCALES

    rows = [
        {
            "seed": str(seed),
            "pairs": [[3, [[0, sign]]]],
            "ending": sign == 1,
            "margins": [[1.0, *([0.0] * (len(SCALES) - 1))]],
        }
        for seed in range(10)
        for sign in (-1, 1)
    ]
    search = Search(width=3, samples=2)
    model, stats = fit(rows, "watcher", search, turns=True, study_limits=True)
    assert model.limit_weights is None
    comparison = stats["limit_comparison"]
    assert comparison["fights"] == 10 and comparison["pairs"] == 20
    proposal = {"turns": True, "study_limits": True, "penalty": 1, "search": search.export()}
    history = [{"round": 25, "proposal": proposal, "training": stats}]
    choice = limit_trial(history)
    assert choice["parent"] == 25 and choice["turns"] and choice["limits"]
    assert choice["search"] == proposal["search"] and choice["penalty"] == 1
    assert limit_trial(history + [{"proposal": choice}]) is None
    after = comparison["after"]
    for key in ("starts", "endings", "accuracy", "fold_losses"):
        old = after[key]
        after[key] = 0 if key == "accuracy" else comparison["before"][key]
        assert limit_trial(history) is None
        after[key] = old


def test_within_turn_weights_apply_only_during_expansion(case):
    row = encode(teacher.archive_example(case))
    last = teacher.ending_pairs((case["source"], row))
    search = Search(width=3, samples=2)
    base, _ = fit([row], "watcher", search)
    model, report = fit([row], "watcher", search, partial_rows=[last], parent=base)
    assert report["partial"]["pairs"] == len(last["pairs"]) > 0
    np.testing.assert_array_equal(base.weights, model.weights)
    record = model.export()
    assert record["version"] == 3 and ValueModel.load(record).export() == record
    control = ValueModel.load(controls.untrained(record))
    np.testing.assert_array_equal(control.partial, PRIOR)
    np.testing.assert_array_equal(control.weights, PRIOR)
    fixed, _ = fit([], "watcher", search, parent=model, fixed=True)
    assert fixed.export() == record
    with pytest.raises(ValueError, match="Unknown Heart"):
        ValueModel.load(dict(record, partial={"seed": 1.0}))
    with pytest.raises(ValueError, match="Unknown Heart"):
        ValueModel.load(dict(record, version=1))
    player = battles.battles
    entry, _ = player.entrance(case["source"])
    raw = entry.observation()
    boundary, partial, _ = LearnedBeam(player.game, model)._values(raw)
    old, original, _ = LearnedBeam(player.game, base)._values(raw)
    np.testing.assert_array_equal(boundary, old)
    assert not np.array_equal(partial, original)
    choices = []
    for seed in (14, 29, 45):
        state = entry.copy()
        state.determinize(seed)
        restore(player.game, state)
        choices.append(LearnedBeam(player.game, model).choose())
        assert not player.game.env.pool_live
    assert len(set(choices)) == 1 and choices[0] is not None


def test_recheck_an_archived_training_change_before_using_it_as_advice():
    from scripts.heart_learning import archive, trials
    from scripts.heart_learning.research import reserve_openings

    seed = "557296498453418979"
    train = {seed: archive.training()[seed]}
    battles.setup()
    row = trials.certify(train[seed])
    assert trials.teacher_counts([row])["rechecked"] == 1
    assert trials.teacher_counts([row])["discoveries"] == 0
    assert audit.check_teacher((train[seed]["source"], row)) == 1
    source, witness = teacher.action_jobs(train, [row], {"verified_actions": True})[0]
    assert (
        witness["single"]["step"] == 5 and witness["labels"][0]["alternative"] == "DeceiveReality"
    )
    assert teacher.action_pairs((source, witness))["pairs"]
    parent = {
        "round": 3,
        "proposal": {"search": Search(spread=True).export(), "split_values": True, "endings": True},
        "dev": {"net": 4, "candidate": {"nodes": 100}},
    }
    advice = {
        "round": 2,
        "proposal": {"search": {"matched": True}},
        "dev": {"net": 3, "candidate": {"nodes": 90}},
        "incremental_kills": 0,
        "choice_stats": {"candidate": {"preferred_alternative": 3, "took_alternative": 1}},
    }
    assert not reserve_openings(train, [advice])
    assert not reserve_openings(train, [dict(advice, incremental_kills=1), parent])
    proposal = reserve_openings(train, [advice, parent])
    assert proposal["seeds"] == [seed] and proposal["search"]["reserve"]
    assert proposal["split_values"] and proposal["fixed_state_weights"]
    assert not reserve_openings(train, [advice, parent, {"proposal": proposal}])
    assert trials.checks_choices(proposal)
    prior = ValueModel("watcher", PRIOR, Search(spread=True, samples=2, width=4))
    model = ValueModel("watcher", PRIOR, Search(width=4, samples=2, reserve=True, advice=7), {})
    probe = teacher.compare_choices((source, witness, prior.export(), model.export()))
    for arm in probe["arms"]:
        assert 0 <= arm["surviving_samples"] <= arm["completed_samples"] <= 2
    assert "never_scored" in teacher.choice_stats([probe])["parent"]
    assert audit.check_certified((train[seed], row)) == 1
    row["continuations"].clear()
    with pytest.raises(ValueError, match="archived controls"):
        audit.check_certified((train[seed], row))


def test_learned_reservation_keeps_one_unrepresented_opening_per_world(case):
    player = battles.battles
    search = Search(width=2, samples=2, reserve=True, advice=32)
    model = ValueModel("watcher", PRIOR, search, {"verb/END_TURN": 5.0})
    assert ValueModel.load(model.export()).export() == model.export()
    control = ValueModel.load(controls.untrained(model.export()))
    assert control.search == search and control.actions == {}
    with pytest.raises(ValueError, match="budget"):
        Search(reserve=True)
    with pytest.raises(ValueError, match="budget"):
        Search(reserve=True, advice=12, matched=True)
    beam = LearnedBeam(player.game, model)
    beam.bonus = np.array([0.0, 0.0, 30.0])
    samples = np.array([0, 0, 0, 0, 1, 1, 1])
    scores = np.array([20.0, 19.0, 18.0, 10.0, 15.0, 13.0, 12.0])
    buckets = np.arange(7)
    moves = np.array([0, 0, 1, 2, 2, 2, 1])
    args = samples, scores, buckets, moves
    assert beam._prune(*args, carry=False).tolist() == [0, 1, 4, 5]
    assert beam._prune(*args, carry=True).tolist() == [0, 4, 3, 6]
    assert beam.reserved == 2
    # A preferred action can reach the horizon but cannot change a final score.
    best = np.array([[10.0, 9.0, 8.0], [20.0, 19.0, 18.0]])
    assert beam._select(best, np.arange(3)) == 0
    entry, _ = player.entrance(case["source"])
    choices = []
    for seed in (2, 13, 41):
        state = entry.copy()
        state.determinize(seed)
        restore(player.game, state)
        fresh = LearnedBeam(player.game, model)
        choices.append((fresh.choose(), fresh.reserved, fresh.nodes))
        assert not player.game.env.pool_live
    assert len(set(choices)) == 1 and choices[0][1] > 0


def test_live_features_ignore_draw_order_and_replay_metadata(case):
    entry, _ = battles.battles.entrance(case["source"])
    obs = {k: v.copy() for k, v in entry.observation().items() if k in TABLES}
    x = features(obs)
    weights = np.random.default_rng(7).normal(size=len(PRIOR))
    assert np.allclose(score(obs, weights), x @ weights)
    obs["cards"][:, 10:] = 0
    obs["cards"][:, :, 2] = -5
    obs["seed"] = 42
    obs["outcome"] = "VICTORY"
    assert np.array_equal(features(obs), x)
    with pytest.raises(ValueError, match="matching character"):
        LearnedBeam(battles.battles.game, ValueModel("defect", weights, Search()))
    with pytest.raises(ValueError, match="model format"):
        ValueModel.load({"version": 1, "weights": {"seed": 1}})


def test_losing_turn_labels_use_last_public_screen_before_the_terminal_action(case):
    row = encode(teacher.archive_example(case))
    jobs = teacher.ending_jobs({SEED: case}, [row, {"labels": []}])
    assert jobs == [(case["source"], row)]
    extra = teacher.ending_pairs(jobs[0])
    ((turn, sparse),) = extra["pairs"]
    entry, _ = battles.battles.entrance(case["source"])
    lost = row["losses"][0]
    before = teacher.branch(entry, lost, len(lost) - 1).observation()
    assert turn == before["scalars"][0, 9]
    victory = next(iter(row["wins"].values()))
    _, positive = teacher.inspect_line(entry, victory, True, last=True)[turn]
    expected = positive - features(before)[0]
    assert sparse == [[i, expected[i]] for i in np.flatnonzero(expected)]
    assert [turn, sparse] not in row["pairs"]
    _, weights = matrix([row, extra], None)
    assert weights.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ending source"):
        teacher.ending_pairs(({"seed": "not-this-case"}, row))


def test_actions_are_learned_at_the_public_fork_and_can_be_ablated(case):
    from stsbot.a20.heart_action import move_features, preference

    row = encode(teacher.archive_example(case))
    forks = teacher.action_pairs((case["source"], row))
    assert len(forks["pairs"]) == 1
    parent, _ = fit([row], "watcher", Search())
    search = Search(width=4, samples=2, advice=32, spread=True)
    model, report = fit([], "watcher", search, parent=parent, fixed=True, forks=[forks])
    assert np.array_equal(model.weights, parent.weights)
    assert report["actions"]["loss"] < report["actions"]["initial_loss"]
    assert ValueModel.load(model.export()).export() == model.export()
    entry, _ = battles.battles.entrance(case["source"])
    obs = {k: v[0].copy() for k, v in entry.observation().items()}
    loss, win = row["labels"][0]["actions"]
    assert preference(obs, win, model.actions) > preference(obs, loss, model.actions)
    public = move_features(obs, win)
    obs["cards"][10:] = 0
    obs["seed"] = 42
    assert move_features(obs, win) == public
    control = ValueModel.load(controls.untrained(model.export()))
    assert control.search == model.search and not control.actions
    assert np.array_equal(control.weights, PRIOR)
    row["labels"][0]["step"] = 2
    with pytest.raises(ValueError, match="fork"):
        teacher.action_pairs((case["source"], row))


def test_matched_advice_is_directional_and_does_not_change_unrelated_decisions(case):
    from stsbot.a20.heart_action import advise

    row = encode(teacher.archive_example(case))
    task = teacher.action_pairs((case["source"], row))
    parent, _ = fit([row], "watcher", Search())
    model, stats = fit(
        [], "watcher", Search(advice=48, matched=True), parent=parent, fixed=True, forks=[task]
    )
    assert stats["actions"]["supported_pairs"] == 1
    entry, _ = battles.battles.entrance(case["source"])
    obs = {k: v[0] for k, v in entry.observation().items()}
    original, alternative = row["labels"][0]["actions"]
    costs = np.array([0, 0.1])
    pair = [original, alternative]
    assert advise(obs, pair, costs, model.actions, 48, matched=True) == alternative
    # Reverse the scores, but keep the direction of the recorded substitution.
    reverse = {k: v if k.startswith("support/") else -v for k, v in model.actions.items()}
    assert advise(obs, pair[::-1], costs, reverse, 48) == original
    assert advise(obs, pair[::-1], costs, reverse, 48, matched=True) == alternative
    amplified = {**model.actions, "verb/END_TURN": 10.0}
    assert obs["mask"][0]
    assert advise(obs, [original, 0], costs, amplified, 48) == 0
    assert advise(obs, [original, 0], costs, amplified, 48, matched=True) == original
    with pytest.raises(ValueError, match="budget"):
        Search(matched=True)


def test_only_test_narrower_action_support_after_a_failed_transfer():
    result = {
        "round": 12,
        "proposal": {
            "confirm": True,
            "search": Search(advice=48).export(),
            "parent": 6,
            "penalty": 0.5,
        },
        "choice_stats": {"parent": {"took_alternative": 1}, "candidate": {"took_alternative": 6}},
        "incremental_kills": -8,
    }
    candidate = restrict_actions([result])
    assert candidate["parent"] == 6 and candidate["search"]["matched"]
    assert not candidate["seeds"]
    assert restrict_actions([result, dict(result, proposal=candidate)]) is None
    assert restrict_actions([dict(result, incremental_kills=1)]) is None
    result["choice_stats"]["candidate"]["took_alternative"] = 0
    assert restrict_actions([result]) is None


def test_middle_comparison_conditions_on_reaching_turn_four():
    study = FROZEN / "study/rounds"
    history = [read(study / f"{i:03d}/result.json") for i in range(9)]
    for i in range(9, 12):
        history.append(dict(deepcopy(history[0]), round=i))
    for i, trial in enumerate(history):
        if i != 6:
            trial["dev"]["net"] = 0
    other = history[10]["dev"]
    other["net"] = 12
    other["candidate"].update(turn4=160, kills=27, losses={"middle": 126})
    assert middle_policy(history) is None
    other["candidate"]["turn4"] = 181
    proposal = middle_policy(history)
    assert proposal["parent"] == 6 and proposal["middle_round"] == 10
    assert proposal["evidence"]["specialist"] == {"turn4": 181, "middle_deaths": 126}
    assert not proposal["seeds"] and middle_policy([*history, {"proposal": proposal}]) is None
    ending = closing_states(history)
    assert ending["endings"] and ending["parent"] == 6
    assert ending["evidence"] == {"deaths_through_turn_6": 323, "total_losses": 344}
    assert closing_states([*history, {"proposal": ending}]) is None
    history[-1]["incremental_kills"] = 1
    assert closing_states(history) is None


def test_middle_model_uses_visible_turn_and_counts_both_searches(monkeypatch, case):
    game = battles.battles.game
    main = ValueModel("watcher", PRIOR + 1, Search(width=4))
    middle = ValueModel("watcher", PRIOR - 1, Search(width=8, advice=7), {"damage": 1})
    model, _ = fit([], "watcher", main.search, parent=main, fixed=True, middle=middle)
    assert model.export()["version"] == 2
    assert ValueModel.load(model.export()).export() == model.export()
    control = ValueModel.load(controls.untrained(model.export()))
    for arm in (control, control.middle):
        assert np.array_equal(arm.weights, PRIOR) and not arm.actions
    with pytest.raises(ValueError, match="middle-turn"):
        ValueModel("watcher", PRIOR, Search(), middle=model)
    with pytest.raises(ValueError, match="middle-turn"):
        ValueModel("defect", PRIOR, Search(), middle=main)
    beam = LearnedBeam(game, model)
    state = np.zeros((1, 68), dtype=int)

    def choose(self):
        self.nodes += self.width
        return self.width

    monkeypatch.setattr(game, "observe", lambda: {"scalars": state})
    monkeypatch.setattr(HeartBeam, "choose", choose)
    for t in (1, 3, 4, 5, 6, 7):
        state[0, 9] = t
        assert beam.choose() == (8 if 4 <= t <= 6 else 4)
    assert beam.nodes == 36


def test_wrath_search_budget_is_recomputed_from_the_current_public_screen(monkeypatch, case):
    game = battles.battles.game
    search = Search(width=12, wrath_width=24)
    model = ValueModel("watcher", PRIOR, search)
    assert ValueModel.load(model.export()).search == search
    with pytest.raises(ValueError, match="budget"):
        Search(width=12, wrath_width=12)
    with pytest.raises(ValueError, match="Watcher"):
        ValueModel("silent", PRIOR, search)
    beam = LearnedBeam(game, model)
    state = np.zeros((1, 68), dtype=int)
    monkeypatch.setattr(game, "observe", lambda: {"scalars": state})
    monkeypatch.setattr(HeartBeam, "choose", lambda self: (self.width, self.carry_width))
    s = battles.battles.s
    state[0, [s["turn"], s["stance"], s["hp"], s["block"], s["incoming_max"]]] = [2, 2, 10, 3, 13]
    assert beam.choose() == (24, 12)
    for name, value in (("runic_dome", 1), ("obs_overflow", 1), ("stance", 1), ("block", 4)):
        old = state[0, s[name]]
        state[0, s[name]] = value
        assert beam.choose() == (12, 6)
        state[0, s[name]] = old
    assert beam.choose() == (24, 12)
    assert beam.wide_calls == 2
    for option in (False, -1, 2, 4):
        with pytest.raises(ValueError, match="budget"):
            Search(wrath_width=24, extra_stance=option)
    with pytest.raises(ValueError, match="budget"):
        Search(extra_stance=0)
    neutral = ValueModel("watcher", PRIOR, Search(wrath_width=24, extra_stance=0))
    updated = LearnedBeam(game, ValueModel.load(neutral.export()))
    state[0, s["stance"]] = 0
    assert beam.choose() == (12, 6) and updated.choose() == (24, 12)
    state[0, s["runic_dome"]] = 1
    assert updated.choose() == (12, 6)
    state[0, s["runic_dome"]] = 0
    state[0, s["stance"]] = 2
    assert updated.choose() == (24, 12)


def test_runic_dome_never_triggers_the_wrath_budget_on_a_recorded_loss(case):
    from scripts.heart_learning.archive import development

    folder = FROZEN / "study/rounds/006"
    seed = "12010444241784733847"
    pair = next(r for r in read(folder / "development.jsonl.gz") if r["seed"] == seed)
    arm = pair["arms"][1]
    source = development()[seed]["source"]
    won, total, warnings, last = battles.warning_history((source, arm))
    assert not won and total == len(arm["moves"]) and not warnings and not last
    entry, _ = battles.battles.entrance(source)
    state = teacher.branch(entry, arm["moves"], total - 1)
    original = state.observation()
    s = original["scalars"][0]
    assert s[17] and s[61] == 2 and s[67] >= s[4] + s[6]
    record = read(folder / "model.json")
    record["search"]["wrath_width"] = 48
    game = battles.battles.game
    model = ValueModel.load(record)
    for shuffle in (41, 89, 271):
        other = state.copy()
        other.determinize(shuffle)
        assert np.array_equal(features(original), features(other.observation()))
        restore(game, other)
        beam = LearnedBeam(game, model)
        assert beam.choose() == arm["moves"][-1]
        assert not beam.wide_calls and not game.env.pool_live


def test_dome_actions_match_even_when_end_turn_would_take_different_damage(case):
    from scripts.heart_learning.archive import development
    from stsbot.a20.tactics import VERB

    folder = FROZEN / "study/rounds/006"
    seed = "12010444241784733847"
    pair = next(r for r in read(folder / "development.jsonl.gz") if r["seed"] == seed)
    entry, _ = battles.battles.entrance(development()[seed]["source"])
    state = teacher.branch(entry, pair["arms"][1]["moves"], 5)
    obs = state.observation()
    assert obs["scalars"][0, 17] and obs["scalars"][0, 9] == 2
    end = int(np.flatnonzero(VERB == "END_TURN")[0])
    assert obs["mask"][0, end]
    game = battles.battles.game
    model = ValueModel.load(read(folder / "model.json"))
    choices = {}
    for key in range(1234, 1258):
        other = state.copy()
        other.determinize(key)
        before = other.observation()
        np.testing.assert_array_equal(features(before, limits=True), features(obs, limits=True))
        np.testing.assert_array_equal(before["mask"], obs["mask"])
        # The reported damage bound is the same. Actual damage after ending
        # the turn can still differ because the enemy intent is hidden.
        witness = other.copy()
        assert not witness.step(end)
        hp = int(witness.observation()["scalars"][0, 4])
        if hp not in choices:
            restore(game, other)
            choices[hp] = LearnedBeam(game, model).choose()
    assert len(choices) > 1
    assert set(choices.values()) == {pair["arms"][1]["moves"][5]}
    assert not game.env.pool_live


def test_widening_requires_concentrated_losses_and_is_tried_once():
    parent = {
        "round": 6,
        "dev": {"net": 10, "candidate": {"nodes": 1}},
        "proposal": {"search": Search(width=24).export(), "penalty": 1},
    }
    advice = {
        "dev": {"net": 8, "candidate": {"nodes": 1}},
        "proposal": {"search": Search(advice=48, matched=True).export()},
        "incremental_kills": -2,
    }
    history = [parent, advice]
    assert warning_target(history, "watcher") == parent
    assert not warning_target(history, "silent")
    assert not warning_target([parent, dict(advice, incremental_kills=1)], "watcher")
    losses = [(False, 10, 3, True)] * 3 + [(False, 10, 0, False)]
    assert not widen_on_warning(parent, losses + [(True, 10, 3, True)])
    assert not widen_on_warning(parent, [(False, 10, 5, True)])
    assert not widen_on_warning(parent, losses[-1:])
    proposal = widen_on_warning(parent, losses + [(True, 10, 1, False)])
    assert proposal["search"]["wrath_width"] == 48
    assert proposal["evidence"]["warnings"] == 10 and proposal["evidence"]["calls"] == 50
    assert not warning_target([*history, {"proposal": proposal}, advice], "watcher")


def test_frozen_state_and_action_comparisons_follow_the_development_history():
    results = []
    for i, draws in enumerate((3, 3, 5, 7, 9, 3)):
        results.append(
            {
                "round": i,
                "dev": {"net": i, "candidate": {"nodes": draws * 1000}},
                "proposal": {"search": Search(samples=draws).export()},
            }
        )
    wide = propose({}, results, set(), 5)
    assert wide["fixed_state_weights"] and wide["parent"] == 2
    assert wide["search"]["spread"] and not wide["seeds"]
    results.append(
        {"round": 6, "dev": {"net": 10, "candidate": {"nodes": 10000}}, "proposal": wide}
    )
    action = propose({}, results, set(), 5)
    assert action["search"] == {**wide["search"], "advice": 32.0}
    assert action["parent"] == 6
    results.append(
        {"round": 7, "dev": {"net": 3, "candidate": {"nodes": 9000}}, "proposal": action}
    )
    efficient = propose({}, results, set(), 5)
    assert efficient["parent"] == 6 and efficient["search"]["samples"] == 3


def test_repeated_pressure_losses_keep_the_collection_but_isolate_the_fit():
    history = [read(FROZEN / f"study/rounds/{i:03d}/result.json") for i in range(19)]
    base = history[17]["proposal"]
    search = dict(base["search"], pressure=0.5)
    assert not stalled_search(history[:-1], base, "middle", search)
    assert not stalled_search(history, base, "middle", dict(search, samples=7))
    assert not stalled_search(history, base, "middle", base["search"])
    for change in ({"discoveries": 0}, {"incremental_kills": 1}):
        assert not stalled_search(
            [*history[:-1], dict(history[-1], **change)], base, "middle", search
        )
    used = {s for r in history for s in r["proposal"]["seeds"]}
    proposal = propose(archive.training(), history, used, 64)
    assert proposal["discovery_phase"] == "middle" and proposal["parent"] == 17
    assert proposal["seeds"] and not used.intersection(proposal["seeds"])
    assert all(proposal[key] == base[key] for key in ("focus", "search", "penalty", "endings"))
    assert proposal["evidence"] == {
        "rounds": [10, 15, 18],
        "development_deltas": [-1, -5, -4],
        "discoveries": 18,
        "search_change": {"pressure": [0.3, 0.5]},
    }
    assert trials.no_new_examples(proposal, [{"labels": []}])
    assert not trials.no_new_examples(proposal, [{"labels": [{"turn": 4}]}])


def test_audit_reuses_one_entrance_but_checks_each_distinct_public_record(monkeypatch):
    battles.setup()
    player = battles.battles
    entrance = player.entrance
    replay = release.replay
    starts, checks = [], []

    def observed(source):
        starts.append(source["seed"])
        return entrance(source)

    def checked(*args, **kwargs):
        checks.append(args[2])
        return replay(*args, **kwargs)

    monkeypatch.setattr(player, "entrance", observed)
    monkeypatch.setattr(release, "replay", checked)
    pairs = [read(FROZEN / f"study/rounds/{i:03d}/development.jsonl.gz")[0] for i in (0, 1)]
    seed = pairs[0]["seed"]
    source = archive.development()[seed]["source"]
    assert audit.check_history((source, [*pairs, pairs[0]])) == seed
    assert starts == [seed]
    assert len(checks) == 3
    damaged = deepcopy(pairs[0])
    damaged["arms"][1]["stats"]["end_hp"] += 1
    with pytest.raises(ValueError, match="outcomes differ"):
        audit.check_history((source, [pairs[0], damaged]))
    with pytest.raises(ValueError, match="mismatched Heart pair"):
        audit.check_history((source, [pairs[0], dict(pairs[0], index=-1)]))


def test_sample_prioritizes_changed_moves_without_reading_outcomes(monkeypatch):
    cases = [{"seed": str(i), "index": i} for i in range(3)]
    pairs = [dict(case, arms=[{"moves": [1, 2]}, {"moves": [1, 2]}]) for case in cases]
    pairs[1]["arms"][1]["moves"] = [1, 3, 4]
    monkeypatch.setattr(public_check, "LIMIT", 2)
    sample = public_check.positions(cases, pairs)
    assert sample[0] == (cases[1], [1, 3, 4], 1)
    assert sample[1][2] == 0
    assert sample == public_check.positions(cases[::-1], pairs[::-1])
    with pytest.raises(ValueError, match="Different development source"):
        public_check.positions(cases[::-1], pairs)
    with pytest.raises(ValueError, match="No development positions"):
        public_check.positions([], [])
    pairs[0]["arms"][1]["moves"].append(3)
    with pytest.raises(ValueError, match="Different endings"):
        public_check.positions(cases, pairs)


def test_live_check_rejects_a_changed_decision_in_a_resampled_world(tmp_path, monkeypatch):
    monkeypatch.setattr(public_check, "LIMIT", 1)
    dev = archive.development()
    frozen = read(FROZEN / "cycles/001/selection.json")
    result = public_check.ensure(FROZEN, tmp_path, dev, frozen)
    assert len(result["positions"]) == 1
    assert result["positions"][0]["calls"] == 4
    assert public_check.ensure(FROZEN, tmp_path, dev, frozen) == result
    with pytest.raises(ValueError, match="public check binding"):
        public_check.verify(FROZEN, tmp_path, dev, dict(frozen, attempt=42))
    calls = []
    original = public_check.HeartPlayer.__call__

    def different_after_resampling(self, obs, screen):
        action = original(self, obs, screen)
        calls.append(action)
        return action if len(calls) == 1 else action + 1

    monkeypatch.setattr(public_check.HeartPlayer, "__call__", different_after_resampling)
    with pytest.raises(ValueError, match="Live decision changed"):
        public_check.verify(FROZEN, tmp_path, dev, frozen, reinfer=True)
    assert len(calls) == 2


@pytest.mark.parametrize("action", [False, True])
def test_hidden_reshuffle_cannot_change_live_decision(case, monkeypatch, action):
    game = battles.battles.game
    entry, _ = battles.battles.entrance(case["source"])
    search = Search(width=3, samples=2, advice=32 if action else 0, spread=action)
    actions = {"verb/PLAY": 0.5} if action else None
    beam = LearnedBeam(game, ValueModel("watcher", PRIOR, search, actions))
    roots = game.env.pool_roots
    samples = []

    def public(slots, seeds, **options):
        assert seeds is not None
        samples.append(list(seeds))
        return roots(slots, seeds, **options)

    monkeypatch.setattr(game.env, "pool_roots", public)
    actions = []
    for seed in [41, 89]:
        copy = entry.copy()
        copy.determinize(seed)
        restore(game, copy)
        actions.append(beam.choose())
        assert game.env.pool_live == 0
    assert actions[0] is not None and actions[0] == actions[1]
    assert len(samples) == 2 and samples[0] == samples[1]


def arm(win, turn, hp=None, boss=None):
    return {
        "stats": {
            "win": int(win),
            "end_turn": turn,
            "hp4": hp,
            "boss4": boss,
            "nodes": 20,
            "calls": 5,
            "fallback": 0,
        }
    }


def test_matched_denominators_and_no_promotion_for_progress():
    pairs = [
        {"seed": "1", "arms": [arm(False, 3), arm(True, 8, 40, 620)]},
        {"seed": "2", "arms": [arm(True, 8, 41, 560), arm(False, 6, 45, 620)]},
    ]
    dev = summarize(pairs)
    assert dev["candidate"]["per_start"] is None
    assert dev["candidate"]["turn4"] == 2 and dev["net"] == 0
    assert dev["gained"] == dev["lost"] == dev["p"] == 1
    assert dev["player_hp_change"] == 4 and dev["boss_hp_change"] == 60
    assert verdict(dev) == "more Heart HP remained at turn four"
    measured = summarize(pairs, starts=40)
    assert measured["candidate"]["per_start"] == 1 / 40
    assert measured["candidate"]["per_entrance"] == 1 / 2
    good = {"gained": 8, "lost": 0}
    assert not gate(dev, good, good, 1)["promote"]
    assert not gate(good, None, good, 1)["promote"]
    assert not gate(good, good, {"gained": 1, "lost": 0}, 1)["promote"]
    assert gate(good, good, good, 1)["promote"]
    assert not gate(good, good, good, 4)["promote"]
    assert exact(8, 0) == 2 / 256
    assert exact(0, 0) == 1
    assert not gate(good, good, summarize([], starts=5), 1)["promote"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(pairs * 2)


def test_next_hypothesis_adapts_to_misses_and_avoids_spent_seeds():
    train = {
        str(i): {"reference": arm(False, turn), "status": "win" if i < 4 else "death"}
        for i, turn in enumerate((2, 3, 5, 9, 2))
    }
    assert diagnose(train)["opening"]["forced"] == 1
    initial = propose(train, [], set(), 1)
    dev = summarize([{"seed": "30", "arms": [arm(False, 2), arm(False, 2)]}])
    history = [{"proposal": initial, "dev": dev, "round": 0}]
    experiment = propose(train, history, set(), 1)
    assert experiment["focus"] == "opening" and len(experiment["seeds"]) == 1
    dev["candidate"]["losses"] = {"finish": 8}
    assert propose(train, history, set(), 1)["focus"] == "finish"
    assert propose(train, history, {"3"}, 1)["focus"] != "finish"
    assert propose(train, history, {"0", "1", "2", "3"}, 1) is None


def test_lessons_identify_a_regression_even_when_the_original_baseline_loses():
    previous = [
        {"seed": str(i), "index": i, "arms": [arm(0, 2), arm(1, 7, 25, 100)]} for i in range(2)
    ]
    current = deepcopy(previous)
    current[1]["arms"][1] = arm(0, 3)
    assert summarize(current)["net"] == 1
    result = {
        "round": 2,
        "proposal": {"question": "more hands", "seeds": []},
        "new_pairs": 0,
        "single_changes": 0,
    }
    finding = lesson(relative_to(current, previous), 1, result)
    assert finding["net"] == -1 and finding["lost"] == 1
    assert finding["loss_change"]["opening"] == 1
    assert finding["outcome"] == "fewer fights survived the first attack cycle"


def test_resume_and_isolation(tmp_path, case):
    proof = encode(teacher.archive_example(case))
    path = tmp_path / "labels.jsonl.gz"
    write(path, [proof])
    assert read(path) == [proof]
    manifest = tmp_path / "experiment.json"
    commit(manifest, {"train": [SEED]})
    commit(manifest, {"train": [SEED]})
    with pytest.raises(ValueError, match="input changed"):
        commit(manifest, {"train": []})
    train = {SEED: case}
    with pytest.raises(ValueError, match="overlapping"):
        run(tmp_path, train, deepcopy(train), "watcher", rounds=1, batch=1, workers=1)
