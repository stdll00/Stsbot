"""Independently replay Watcher Heart experiments, including all offline witnesses."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import replay_episodes

from scripts.seed_audit import read_rows
from scripts.watcher_archive import primary, trace
from scripts.watcher_repeat import archives
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.review import describe
from stsbot.a20.tactics import VERB

DATA = Path("experiments/watcher-lines")


def replay(
    game, entry, moves, label, stats=None, *, show=False, expected_turn=None, check_overflow=False
):
    """Reconstruct every move with the real engine, without loading a model."""
    if not isinstance(moves, list) or not moves:
        raise ValueError(f"{label}: expected a nonempty action list")
    game.env.load_episode(0, entry.copy())
    obs = entry.observation()
    turn = game.schema.col("scalars", "turn")
    hp = game.schema.col("scalars", "hp")
    enemy = game.schema.col("monsters", "hp")
    hp4 = boss4 = None
    first4 = len(moves)
    overflow = game.schema.col("scalars", "obs_overflow") if check_overflow else None
    overflows = 0
    for i, action in enumerate(moves):
        mask = obs["mask"][0]
        if type(action) is not int or not 0 <= action < len(mask) or not mask[action]:
            raise ValueError(f"{label}: illegal action at Heart step {i + 1}")
        state = obs["scalars"][0]
        if overflow is not None and state[overflow]:
            overflows += 1
        t = int(state[turn])
        if hp4 is None and t >= 4:
            first4 = i
            hp4 = int(state[hp])
            boss4 = int(obs["monsters"][0, :, enemy].sum())
        if show:
            name = f"[{VERB[action]}] " + describe({k: v[0] for k, v in obs.items()}, action)
            print(
                f"{i + 1:3d}  T{t:2d}  HP {state[hp]:3d}  Heart {obs['monsters'][0, :, enemy].sum():3d}  {name}"
            )
        done = bool(game.step([action])["terminated"][0])
        if done != (i == len(moves) - 1):
            raise ValueError(f"{label}: wrong terminal step at Heart step {i + 1}")
        obs = game.observe()
    result = game.result(0)
    win = result["heart_killed"]
    if result["act"] != 4 or bool(win) != (result["outcome"] == "VICTORY"):
        raise ValueError(f"{label}: inconsistent Heart outcome")
    if expected_turn is not None and t != expected_turn:
        raise ValueError(f"{label}: expected a terminal action on turn {expected_turn}, got {t}")
    if show:
        print(result["outcome"], "HP", result["hp"])
    check = {
        "win": win,
        "hp4": hp4,
        "boss4": boss4,
        "end_turn": t,
        "end_hp": result["hp"],
    }
    if stats is not None and any(stats[k] != v for k, v in check.items()):
        raise ValueError(f"{label}: outcomes differ from replay")
    if check_overflow and stats is not None and stats.get("overflow_calls", 0) != overflows:
        raise ValueError(f"{label}: observation overflow count changed")
    return win, moves[:first4]


def paired(control, other):
    gained, lost = len(other - control), len(control - other)
    n = gained + lost
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
    return {"wins": len(other), "gained": gained, "lost": lost, "p": round(p, 6)}


def records(path):
    items = {}
    for row in read_rows(path):
        seed = row["seed"]
        if not isinstance(seed, str) or seed in items:
            raise ValueError(f"Invalid or duplicate seed: {seed}")
        items[seed] = row
    return items


def verify(root, *, repeat=False, show=None):
    results = records(root / ("repeat.jsonl.gz" if repeat else "rows.jsonl.gz"))
    if len(results) != (268 if repeat else 408):
        raise ValueError("Incomplete Heart panel")
    if not repeat:
        more = records(root / "continued.jsonl.gz")
        extended = records(root / "extended.jsonl.gz")
        if more.keys() != results.keys() or extended.keys() != results.keys():
            raise ValueError("Different sets of Heart entrances")
    game = Runs(1, 0, character="watcher")
    methods = ["baseline", "control", "policy", "continued"]
    if not repeat:
        methods.extend(["best", "extended"])
    wins = {k: set() for k in methods}
    fourth = {k: [] for k in ("control", "policy")}
    trials = 0
    seen = set()
    examples = []
    sources = archives() if repeat else primary()
    for source in sources:
        key = source["seed"]
        if key in seen:
            raise ValueError(f"Duplicate archive seed: {key}")
        seen.add(key)
        if show and key != show:
            continue
        base = source["baseline"]
        source_trace = trace(game.schema, int(key), base)
        if source_trace is None:
            if key in results:
                raise ValueError("Missing Heart entrance")
            continue
        row = results.pop(key)
        start, hp, victory = source_trace
        (entry,), _ = replay_episodes(
            config_for("watcher"), [int(key)], base, [0, len(base)], [start], num_threads=1
        )
        if (
            entry is None
            or row.get("hp", hp) != hp
            or (not repeat and row["index"] != source["index"])
        ):
            raise ValueError("Different Heart entrance")
        if victory:
            wins["baseline"].add(key)
        if not repeat:
            row["continued"] = more[key]["continued"]
            row["stats"].update(more[key]["stats"])
        openings = {}
        for name in ("control", "policy", "continued"):
            stats = row["stats"][name]
            if show:
                print(name)
            win, openings[name] = replay(game, entry, row[name], name, stats, show=bool(show))
            if win:
                wins[name].add(key)
            if name in fourth and stats["hp4"] is not None:
                fourth[name].append([stats["hp4"], stats["boss4"]])
        if openings["continued"] != openings["policy"]:
            raise ValueError("Late search changed the opening")
        if not repeat:
            choices = {"control": row["control"], "policy": row["policy"]}
            for i, line in enumerate(row["lines"], 1):
                trials += 1
                _, opening = replay(game, entry, line["moves"], "recorded", line)
                if line["opening"] != opening:
                    raise ValueError("Wrong boundary of recorded line")
                choices[f"recorded-{i}"] = line["moves"]
            if choices[row["source"]] != row["best"]:
                raise ValueError("Wrong winning line source")
            if show:
                print("best", row["source"])
            win, _ = replay(game, entry, row["best"], "best", row["stats"]["best"], show=bool(show))
            if win:
                wins["best"].add(key)
            witness = extended[key]["actions"]
            if witness:
                if show:
                    print("extended")
                if not replay(game, entry, witness, "extended", show=bool(show))[0]:
                    raise ValueError("Invalid extended witness")
                wins["extended"].add(key)
        case = [name for name in methods if key in wins[name]]
        if case:
            examples.append({"seed": key, "hp": hp, "won": case, "source": row.get("source")})
        if show:
            return
    if show:
        raise ValueError("Unknown seed")
    if (
        results
        or len(seen) != (398 if repeat else 630)
        or len(wins["baseline"]) != (7 if repeat else 10)
    ):
        raise ValueError("Incomplete or inconsistent archive")
    if not repeat:
        wins["through12"] = wins["best"] | wins["extended"]
    wins["any_experiment"] = set.union(*(v for k, v in wins.items() if k != "baseline"))

    def compare(reference):
        result = {}
        for name, seeds in wins.items():
            values = paired(wins[reference], seeds)
            # Retrospectively choosing among recorded worlds is not a competing policy.
            if name not in ("control", "policy", "continued", "baseline"):
                del values["p"]
            result[name] = values
        return result

    summary = {
        "n": 268 if repeat else 408,
        "at_least_one_win_including_archive": len(examples),
        "relative_to_control": compare("control"),
        "relative_to_baseline": compare("baseline"),
        "continued_vs_policy": paired(wins["policy"], wins["continued"]),
        "turn4": {
            k: {
                "n": len(rows),
                "mean_hp": round(float(np.mean(rows, 0)[0]), 2),
                "mean_heart_hp": round(float(np.mean(rows, 0)[1]), 2),
            }
            for k, rows in fourth.items()
        },
        "recorded_continuations": trials,
        "examples": examples,
    }

    if not repeat:
        summary["sources"] = dict(Counter(r["source"] for r in examples if "best" in r["won"]))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--seed", help="Display the full decisions on one archived Heart entrance")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.seed:
        return verify(
            args.root, repeat=args.seed in records(args.root / "repeat.jsonl.gz"), show=args.seed
        )
    report = {k: verify(args.root, repeat=k == "repeat") for k in ("primary", "repeat")}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
