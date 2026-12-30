"""Verify complete Shield and Spear comparisons without any policy inference."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from sts_env import replay_games

from scripts.ascension_replay import replay
from scripts.eval_silent_shield import DATA, check
from scripts.silent_copilot import _by_step, _check_combat_plan
from scripts.silent_deck_cases import profile
from scripts.silent_shield_starts import COHORTS, PANELS, ROOT, starts
from stsbot.a20.compare import mcnemar
from stsbot.a20.copilot_view import action_name
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.keys import KeyGuard
from stsbot.a20.silent_deck import SilentDeck
from stsbot.a20.silent_shield import SHIELD, SPEAR


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        yield from map(json.loads, f)


def controls():
    by_seed = {}
    for row in records(ROOT / "experiments/silent-heart/heart.jsonl.gz"):
        if row["arm"] != "heart" or row["game_seed"] in by_seed:
            raise ValueError("Unexpected Heart control")
        by_seed[row["game_seed"]] = row
    return by_seed


def control(source, by_seed):
    step = source["heart_step"]
    if step is None:
        return source
    row = by_seed[source["game_seed"]]
    if (
        row["source"] != source["source"]
        or row["start"] != step
        or row["actions"][:step] != source["actions"][:step]
        or row["heart_start_hp"] != source["heart_start_hp"]
        or row["heart_start_potions"] != source["heart_start_potions"]
    ):
        raise ValueError("Wrong archived Heart entry")
    return row


def check_plans(row, guard):
    actions = row["actions"]
    n = len(actions)
    obs = guard.schema.alloc_rows(n, ("mask", "scalars", "monsters"))
    result = replay_games(
        config_for("silent"), [int(row["game_seed"])], actions, [0, n], None, obs, num_threads=1
    )
    if result["status"][0] or result["t"][0] != n:
        raise ValueError("Could not reconstruct plan checkpoints")
    for mode in ("shield", "heart"):
        for step, plan in _by_step(row.get(f"{mode}_plans", []), n).items():
            view = {k: v[step] for k, v in obs.items()}
            _check_combat_plan(guard, view, step, plan, None, actions[step], mode=mode)


def case(row, schema):
    """Show both decks and the actual Shield and Spear plays in turn order."""
    result = profile(row, schema, SilentDeck(schema))
    result["hp_left"] = row["hp"]
    turns = []
    steps = row["actions"]
    obs = schema.alloc_rows(len(steps), ("scalars", "monsters", "potions", "cards", "mask"))
    status = replay_games(
        config_for("silent"),
        [int(row["game_seed"])],
        steps,
        [0, len(steps)],
        None,
        obs,
        num_threads=1,
    )
    if status["status"][0] or not status["terminated"][0]:
        raise ValueError("Could not reconstruct example")
    s = {c.name: c.offset for c in schema["scalars"].columns}
    enemies = {SHIELD, SPEAR}
    for i in range(result["shield_spear"]["step"], len(steps)):
        view = {k: v[i] for k, v in obs.items()}
        if enemies.isdisjoint(view["monsters"][:, schema.col("monsters", "monster_id")]):
            break
        state = view["scalars"]
        turn = int(state[s["turn"]])
        if not turns or turns[-1]["turn"] != turn:
            turns.append(
                {
                    "step": i,
                    "turn": turn,
                    "hp": int(state[s["hp"]]),
                    "incoming": None if state[s["runic_dome"]] else int(state[s["incoming_max"]]),
                    "actions": [],
                }
            )
        turns[-1]["actions"].append(action_name(view, schema, steps[i]))
    result["turns"] = turns
    return result


def verify(source, candidate, by_seed, *, guard=None, cases=None):
    guard = guard or KeyGuard(Runs(1, 2026, character="silent").schema)
    old = control(source, by_seed)
    replay(old)
    new = check(source, candidate)
    if new["start"] != source["start"] or not new["shield_plans"]:
        raise ValueError("Wrong Shield and Spear entry or missing plans")
    result = {
        k: source[k]
        for k in ("cohort", "seed", "index", "game_seed", "start", "shield_hp", "shield_potions")
    }
    for arm, entry, outcome in (("control", source, old), ("shield", new, new)):
        if (outcome["seed"], outcome["index"]) != (source["seed"], source["index"]):
            raise ValueError("Wrong seed or index")
        check_plans(outcome, guard)
        result.update(
            {
                f"{arm}_turns": entry["shield_turns"],
                f"{arm}_heart_reached": int(entry["heart_step"] is not None),
                f"{arm}_heart_hp": entry["heart_start_hp"],
                f"{arm}_heart_potions": entry["heart_start_potions"],
                f"{arm}_heart_killed": outcome["heart_killed"],
                f"{arm}_hp_left": outcome["hp"],
            }
        )
    plans = new["shield_plans"]
    result["checks"] = len(plans)
    result["changes"] = sum(p["prior"] != p["pick"] for p in plans)
    result["same_actions"] = int(old["actions"] == new["actions"])
    if cases is not None and (old["heart_killed"] or new["heart_killed"]):
        cases.append(
            {
                "cohort": source["cohort"],
                "seed": source["seed"],
                "index": source["index"],
                "control": case(dict(old, variant="control"), guard.schema),
                "shield": case(new, guard.schema),
            }
        )
    return result


def summary(rows):
    if not rows:
        raise ValueError("No paired games")
    report = {
        "starts": len(rows),
        **{k: sum(r[k] for r in rows) for k in ("checks", "changes", "same_actions")},
    }
    for arm in ("control", "shield"):
        reached = [r for r in rows if r[f"{arm}_heart_reached"]]
        hp = [r[f"{arm}_heart_hp"] for r in reached]
        pots = [r[f"{arm}_heart_potions"] for r in reached]
        deaths = Counter(r[f"{arm}_turns"] for r in rows if not r[f"{arm}_heart_reached"])
        report[arm] = {
            "heart_reached": len(reached),
            "heart_killed": sum(r[f"{arm}_heart_killed"] for r in rows),
            "heart_hp_mean": fmean(hp) if hp else None,
            "heart_hp_per_start": sum(hp) / len(rows),
            "heart_potions": sum(pots),
            "heart_potions_mean": fmean(pots) if pots else None,
            "deaths_by_turn": {str(t): deaths[t] for t in sorted(deaths)},
        }
    both = [r for r in rows if r["control_heart_reached"] and r["shield_heart_reached"]]
    report["both_reached"] = len(both)
    report["paired_hp_delta"] = (
        fmean(r["shield_heart_hp"] - r["control_heart_hp"] for r in both) if both else None
    )
    for key in ("heart_reached", "heart_killed"):
        delta = [r[f"shield_{key}"] - r[f"control_{key}"] for r in rows]
        a, b = delta.count(1), delta.count(-1)
        report[key] = {"gained": a, "lost": b, "p": mcnemar(a, b)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (
        DATA if set(args.cohorts) == set(COHORTS) else Path("runs/shield-subset")
    )
    by_seed = controls()
    guard = KeyGuard(Runs(1, 2026, character="silent").schema)
    candidates = (row for name in args.cohorts for row in records(DATA / f"{name}.jsonl.gz"))
    cases = []
    rows = [
        verify(r, c, by_seed, guard=guard, cases=cases)
        for r, c in zip(starts(args.cohorts), candidates, strict=True)
    ]
    groups = {name: (name,) for name in args.cohorts}
    for label, members in (("combined", tuple(PANELS)), ("dev_final", ("dev", "final"))):
        if set(members).issubset(args.cohorts):
            groups[label] = members
    report = {k: summary([r for r in rows if r["cohort"] in names]) for k, names in groups.items()}
    report["all"] = summary(rows)
    output.mkdir(exist_ok=True, parents=True)
    (output / "cases.json").write_text(
        json.dumps(cases, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    with (output / "paired.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(report, indent=2)
    (output / "summary.json").write_text(text + "\n", encoding="utf8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
