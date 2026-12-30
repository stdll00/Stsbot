"""Isolate the effect of the existing Heart search, keeping every earlier action fixed."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from sts_env import eval_seed, train_seed

from scripts.silent_forecast import write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import TRAIN, actions_for
from scripts.silent_pairs_fit import DATA, training
from scripts.silent_pairs_play import fingerprint, load_policy
from scripts.verify_silent_forecast import play_hearts, recordings
from scripts.verify_silent_pairs import Replay
from scripts.watcher_archive import trace
from stsbot.a20.compare import mcnemar
from stsbot.cli import positive, seed_value


def entrances(row):
    """Include every observed Heart entrance once, without selecting by combat result."""
    if row["floor"] >= 56:
        yield "parent", None, row, row["actions"]
    for root in row["branches"]:
        for kind in ("single", "double"):
            if kind in root and root[kind]["floor"] >= 56:
                yield kind, root["first"]["step"], root[kind], actions_for(row, root, kind)


def public_paths(directory, games, seed, data, minimum):
    """Collect both policies at a fixed floor, including all arrivals that later lost."""
    digest = fingerprint(load_policy(data, "paired"))
    modes = ("combined", "paired")
    streams = [recordings([directory / m]) for m in modes]
    for i, *rows in zip(range(games), *streams, strict=True):
        for mode, row in zip(modes, rows, strict=True):
            if (
                row["index"] != i
                or row["game_seed"] != str(eval_seed(seed, i))
                or row["seed"] != seed
                or row["split"] != "eval"
                or row["variant"] != mode
                or row["ascension"] != 20
                or row["start_floor"] != 0
                or row["illegal_actions"]
                or row["swap"]
                or row["trials"] != 4
                or (mode == "paired" and row["policy"] != digest)
            ):
                raise ValueError("Unexpected evaluation panel")
            if row["floor"] >= minimum:
                yield mode, row


def public(directory, games, seed, data):
    for mode, row in public_paths(directory, games, seed, data, 56):
        yield row, (mode, None, row, row["actions"])


def probe(pairs):
    """Resume just before the opening draw. Share identical public-policy prefixes."""
    replay = Replay()
    starts, labels, seen = [], [], {}
    for row, (kind, step, ending, actions) in pairs:
        seed = row["game_seed"]
        entry, hp, win = trace(replay.schema, int(seed), actions, character="silent")
        if win != ending["heart_killed"]:
            raise ValueError("Wrong original result")
        key = seed, tuple(actions[:entry])
        if key not in seen:
            seen[key] = len(starts)
            starts.append(
                {
                    "index": len(starts),
                    "game_seed": seed,
                    "actions": actions,
                    "draft": [],
                    "forecasts": [],
                }
            )
        labels.append(
            (
                seen[key],
                actions,
                {
                    "index": row["index"],
                    "kind": kind,
                    "step": step,
                    "entry": entry,
                    "hp": hp,
                    "win": int(win),
                    "game_seed": seed,
                },
            )
        )
    if not starts:
        return
    print(len(starts), "distinct Heart entrances", flush=True)
    results = play_hearts(starts, 4, False)
    for k, actions, info in labels:
        new = results[k]
        t = info["entry"]
        if (
            new["index"] != k
            or new["game_seed"] != info["game_seed"]
            or new["actions"][:t] != actions[:t]
        ):
            raise ValueError("Changed the run before entering the Heart")
        replay.play(info["game_seed"], new["actions"], new, offers=False)
        yield dict(
            **info,
            after=new["heart_killed"],
            actions=actions,
            after_actions=new["actions"][t:],
            nodes=sum(h["nodes"] for h in new.get("heart_search", [])),
        )


def summary(rows, teacher, games, seed):
    """Group selected teacher paths by start. Keep both gains and losses."""
    result = {"starts": games, "split": "train" if teacher else "eval", "seed": seed}
    modes = ("search",) if teacher else ("combined", "paired")
    for m in modes:
        paths = rows if teacher else [r for r in rows if r["kind"] == m]
        before = {r["index"] for r in paths if r["win"]}
        after = {r["index"] for r in paths if r["after"]}
        result[m] = {
            "paths": len(paths),
            "seeds_at_heart": len({r["index"] for r in paths}),
            "actor_wins": sorted(before),
            "search_wins": sorted(after),
            "gained": sorted(after - before),
            "lost": sorted(before - after),
        }
        if not teacher:
            result[m]["p"] = mcnemar(len(after - before), len(before - after))
    if not teacher:
        # Apply the same combat change on both sides. Include starts where
        # only one draft reached the Heart in the paired comparison.
        base, trial = (set(result[m]["search_wins"]) for m in modes)
        result["combined -> paired"] = {
            "gained": sorted(trial - base),
            "lost": sorted(base - trial),
            "p": mcnemar(len(trial - base), len(base - trial)),
        }
    return result


def check(rows, teacher, games, seed):
    game = Replay()
    seen = Counter()
    for r in rows:
        i = r["index"]
        actual = int(train_seed(TRAIN, i, 0) if teacher else eval_seed(seed, i))
        key = i, r["kind"], r["step"]
        if not teacher and (r["kind"] not in ("combined", "paired") or r["step"] is not None):
            raise ValueError("Invalid public Heart entrance")
        seen[key] += 1
        if not 0 <= i < games or str(actual) != r["game_seed"] or seen[key] > 1:
            raise ValueError("Duplicate or incorrect Heart source")
        t = r["entry"]
        for actions, win in (
            (r["actions"], r["win"]),
            (r["actions"][:t] + r["after_actions"], r["after"]),
        ):
            if trace(game.schema, actual, actions, character="silent") != (t, r["hp"], bool(win)):
                raise ValueError("Different Heart entry or outcome")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("search", "evaluate"))
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--games", type=positive, required=True)
    p.add_argument("--seed", type=seed_value, default=918542)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    teacher = args.mode == "search"
    seed = TRAIN if teacher else args.seed
    path = args.output / "hearts.jsonl.gz"
    dest = args.output / "hearts.json"
    if args.check:
        rows = list(read(path))
        check(rows, teacher, args.games, seed)
    else:
        if not args.input:
            p.error("Supply --input or --check")
        if teacher:
            pairs = ((r, e) for r in training(args.input, args.games) for e in entrances(r))
        else:
            pairs = public(args.input, args.games, seed, args.data)
        rows = list(probe(pairs))
        write_rows(path, rows)
    report = summary(rows, teacher, args.games, seed)
    if args.check:
        if report != json.loads(dest.read_text(encoding="utf8")):
            raise ValueError("Heart report differs from replay")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
