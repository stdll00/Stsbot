"""Summarize paired Silent policies and reconstruct key timing from recorded moves."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import replay_episodes, replay_games, train_seed

from scripts.silent_ascent import Choices
from scripts.silent_credit_eval import ROOT, cleared, panel, stable
from stsbot.a20.compare import mcnemar
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import VERB
from stsbot.cli import positive, seed_value


def training(root, name, seed, n):
    path = root / "screen" / f"{name}-{seed}-{n}.jsonl.gz"
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    if len(rows) != n:
        raise ValueError("Incomplete screen")
    for i, r in enumerate(rows):
        if (
            r["index"] != i
            or int(r["game_seed"]) != train_seed(seed, i, 0)
            or r["ascension"] != 0
            or r["illegal_actions"]
            or r["start_floor"]
            or r["decisions"] != len(r["actions"])
        ):
            raise ValueError("Unexpected screening row")
    return rows


def compare(rows, baseline=None):
    """Report counts only when no paired control is available."""
    if not rows or (
        baseline is not None
        and [r["game_seed"] for r in rows] != [r["game_seed"] for r in baseline]
    ):
        raise ValueError("Unpaired games")
    metrics = {
        "act2": lambda r: r["act"] >= 2,
        "act3": lambda r: r["act"] >= 3,
        "floor50": lambda r: r["floor"] >= 50,
        "clear": cleared,
        "heart": lambda r: (
            r["heart_start_hp"] is not None if "heart_start_hp" in r else r["floor"] >= 55
        ),
        "kill": lambda r: bool(r["heart_killed"]),
    }
    data = {}
    for k, flag in metrics.items():
        if baseline is None:
            data[k] = {"count": sum(map(flag, rows))}
            continue
        pairs = [(flag(a), flag(b)) for a, b in zip(baseline, rows, strict=True)]
        g = pairs.count((False, True))
        l = pairs.count((True, False))
        data[k] = {
            "count": sum(map(flag, rows)),
            "gain": g,
            "loss": l,
            "p": float(f"{mcnemar(g, l):.8g}"),
        }
    return {"n": len(rows), "metrics": data, "gate": stable(rows)}


def replay(rows, rule, *, ascension=0):
    game = Runs(1, 0, character="silent", ascension=ascension)
    schema = game.schema
    s = {c.name: c.offset for c in schema["scalars"].columns}
    reward = schema.code("decision_kind", "CARD_REWARD")
    emerald = schema.code("room_symbol", "EMERALD")
    symbol = schema.col("paths", "symbol")
    elite = schema.code("room_symbol", "ELITE")
    counts = Counter()
    moves = Counter()
    for row in rows:
        actions = row["actions"]
        n = len(actions)
        args = config_for("silent", ascension=ascension), [int(row["game_seed"])], actions, [0, n]
        log = row.get("interventions", {}).get("moves", [])
        saved = (
            row.get("interventions", {}).get("combat", [])
            if rule is not None and rule.reserve
            else []
        )
        obs = schema.alloc_rows(
            n, tables=schema.obs_tables if log or saved else ("scalars", "mask", "paths")
        )
        result = replay_games(*args, None, obs, num_threads=1)
        st = obs["scalars"]
        if (
            result["status"][0]
            or result["t"][0] != n
            or not result["terminated"][0]
            or result["truncated"][0]
            or not obs["mask"][np.arange(n), actions].all()
            or (st[:, s["ascension"]] != ascension).any()
        ):
            raise ValueError(f"Bad replay at {row['index']}")
        last = replay_episodes(*args, [n - 1], num_threads=1)[0][0]
        game.env.load_episode(0, last)
        if not game.step([actions[-1]])["terminated"][0] or any(
            row[k] != v for k, v in game.result(0).items()
        ):
            raise ValueError("Wrong terminal stats")
        # Re-check the replacement against only the data visible at that decision.
        prev = -1
        for t, old, new in log:
            if not prev < t < n or actions[t] != new or new == old or not obs["mask"][t, old]:
                raise ValueError("Incorrect intervention")
            view = {k: v[t] for k, v in obs.items()}
            if rule.choose(view, old) != new:
                raise ValueError("Rule does not reproduce the intervention")
            moves[schema.enums["decision_kind"][st[t, s["decision_kind"]]]] += 1
            prev = t
        # A retry uses the same actor on a smaller legal set. Check the trigger
        # and the admissible set here independently of its floating-point scores.
        prev = -1
        for t, old, new in saved:
            if not prev < t < n or actions[t] != new or not 0 <= old < obs["mask"].shape[1]:
                raise ValueError("Incorrect potion intervention")
            view = {k: v[t] for k, v in obs.items()}
            mask = rule.reserve.restrict(view, old)
            if (
                not view["mask"][old]
                or mask is None
                or not mask[new]
                or rule.guard.restrict(view, new)
            ):
                raise ValueError("Potion retry does not match the visible state")
            moves["USE_POTION"] += 1
            prev = t
        for name in ("emerald_key", "ruby_key"):
            f = st[st[:, s[name]] > 0, s["floor"]]
            if len(f):
                counts[name + "_by_act1"] += int(f[0] <= 17)
                counts[name + "_by_act2"] += int(f[0] <= 34)
        first = (st[:, s["floor"]] < 16) & (st[:, s["decision_kind"]] == reward)
        counts["first_act_skips"] += int((first & (VERB[actions] == "SKIP")).sum())
        elites = (st[:, s["act"]] == 3) & (st[:, s["room_kind"]] == elite)
        burning = elites & (obs["paths"][:, 0, symbol] == emerald)
        counts["act3_burning"] += int(burning.any())
        counts["act3_elite_deaths"] += int(elites[-1] and row["outcome"] == "DEATH")
        counts["act3_burning_deaths"] += int(burning[-1] and row["outcome"] == "DEATH")
        at = np.flatnonzero(st[:, s["floor"]] == 50)
        if len(at):
            counts["boss_fights"] += 1
            counts["hp_at_boss"] += int(st[at[0], s["hp"]])
            counts["deck_at_boss"] += int(st[at[0], s["deck_size"]])
        if log or saved:
            counts["games_changed"] += 1
    return {"milestones": dict(counts), "interventions": dict(moves)}


def report(root, profiles, seed, n, *, screen=False, verify=False):
    base = "base" if screen else "live"
    result = {"seed": seed, "screen": screen, "arms": {}}
    schema = Runs(1, 0, character="silent", ascension=0).schema
    for name in [base, *profiles]:
        if screen:
            rows = training(root, name, seed, n)
        else:
            rows = panel(root, name, 0, seed, n, None)
        if name == base:
            baseline = rows
        record = compare(rows, baseline)
        if verify:
            values = (
                json.loads((root / "relic_scores.json").read_text(encoding="utf8"))["values"]
                if "relic" in name
                else None
            )
            profile = name.split("-", 1)[1] if name.startswith(("climb-", "fast-")) else "base"
            rule = Choices(
                schema,
                "_".join(p for p in profile.split("_") if p not in ("elite", "spear")) or "base",
                values,
            )
            record.update(replay(rows, rule))
        result["arms"][name] = record
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+")
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--episodes", type=positive, default=256)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    data = report(
        args.root, args.profiles, args.seed, args.episodes, screen=args.screen, verify=args.verify
    )
    text = json.dumps(data, indent=2, allow_nan=False)
    if args.save:
        args.save.write_text(text + "\n", encoding="utf8")
    else:
        print(text)
