"""Regenerate per-cohort metrics, optionally replaying every distinct action sequence."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from sts_env import eval_seed

from scripts.ascension_eval import digest
from scripts.ascension_replay import replay
from scripts.ascension_search import controls, entry, fork_floor, paired
from scripts.model_versions import V1_7_MODELS as MODELS
from stsbot.a20.compare import mcnemar
from stsbot.a20.environment import Runs


def summary(group, name, games, baseline=None):
    n = len(games)
    first = games[0]
    level = int(first["ascension"])
    hero, seed = first["character"], int(first["seed"])
    for i, row in enumerate(games):
        if (
            int(row["seed"]) != seed
            or int(row["index"]) != i
            or int(row["game_seed"]) != eval_seed(seed, i)
            or row["character"] != hero
            or int(row["ascension"]) != level
            or int(row["illegal_actions"])
            or int(row["start_floor"])
            or row["outcome"] in ("NONE", "ENGINE_ERROR", "UNIMPLEMENTED")
        ):
            raise ValueError(f"Invalid {name} run {i}")
    if baseline is not None:

        def identity(r):
            return r["character"], int(r["ascension"]), int(r["game_seed"])

        if list(map(identity, baseline)) != list(map(identity, games)):
            raise ValueError("Unpaired comparison")
    out = {
        "group": group,
        "character": hero,
        "ascension": level,
        "policy": name,
        "seed": seed,
        "n": n,
        "mean_floor": round(sum(int(g["floor"]) for g in games) / n, 3),
    }
    flags = {
        "act3": lambda r: int(r["act"]) >= 3,
        "clear": lambda r: int(r["act"]) == 4 or (int(r["act"]) == 3 and r["outcome"] == "VICTORY"),
        "act4": lambda r: int(r["act"]) == 4,
        "heart": lambda r: (
            r["heart_start_hp"] is not None
            if "heart_start_hp" in r
            else int(r["act"]) == 4 and int(r["floor"]) >= 55 + (level == 20)
        ),
        "wins": lambda r: bool(int(r["heart_killed"])),
    }
    for key, check in flags.items():
        out[key] = sum(map(check, games))
        if baseline is None:
            out[key + "_gain"] = out[key + "_loss"] = out[key + "_p"] = ""
        else:
            pairs = [(check(a), check(b)) for a, b in zip(baseline, games, strict=True)]
            gain = pairs.count((False, True))
            loss = pairs.count((True, False))
            out[key + "_gain"], out[key + "_loss"] = gain, loss
            out[key + "_p"] = round(mcnemar(gain, loss), 7)
    return out


def check_game(row, verify):
    if verify:
        result = replay(row)
        if result["heart_reached"] != int(row["heart_start_hp"] is not None):
            raise ValueError("Inconsistent Heart arrival")


def browser(root, group, variants, verify):
    schema = Runs(1, 0).schema if verify else None
    for path in sorted((root / group).glob("*.jsonl.gz")):
        stem = path.name.split(".")[0]
        hero, level = stem.split("-a")
        before = controls(path, hero, int(level))
        for row in before:
            check_game(row, verify)
        yield summary(group, "live", before)
        for candidate in sorted((root / variants).glob(f"*/{stem}.jsonl.gz")):
            arm = candidate.parent.name
            with gzip.open(candidate, "rt", encoding="utf8") as f:
                after = [json.loads(line) for line in f]
            start = fork_floor(arm, int(level))
            for a, b in zip(before, after, strict=True):
                k = b["prefix_length"]
                if (
                    b["arm"] != arm
                    or not 0 <= k <= len(a["actions"])
                    or a["actions"][:k] != b["actions"][:k]
                ):
                    raise ValueError(f"Changed prefix in {candidate}")
                if a["floor"] < start and (
                    a["actions"] != b["actions"] or b["suffix_counters"] is not None
                ):
                    raise ValueError("Changed run before intervention")
                if verify and a["floor"] >= start:
                    first = entry(a, start, schema) if start else 0
                    if k != first or b["suffix_counters"] is None:
                        raise ValueError(f"Wrong intervention floor in {candidate}")
                if a["actions"] != b["actions"]:
                    check_game(b, verify)
                elif any(
                    b[x] != a[x]
                    for x in (
                        "act",
                        "floor",
                        "outcome",
                        "heart_killed",
                        "hp",
                        "heart_start_hp",
                        "heart_start_potions",
                        "decisions",
                    )
                ):
                    raise ValueError("Inconsistent results for identical actions")
            expected = dict(
                character=hero,
                ascension=int(level),
                arm=arm,
                start_floor=start,
                **paired(before, after),
            )
            if expected != json.loads((candidate.parent / f"{stem}.json").read_text()):
                raise ValueError(f"Incorrect report for {candidate}")
            yield summary(variants, arm, after, before)


def ppo(root):
    folder = root / "ppo"
    for base in sorted(folder.glob("*-base.csv")):
        group, stage = base.stem.removesuffix("-base").rsplit("-s", 1)
        hero = group.split("-")[0]
        with base.open(newline="") as f:
            before = list(csv.DictReader(f))
        for path in sorted(folder.glob(f"{group}-s{stage}-*.csv")):
            label = path.stem.split(f"-s{stage}-")[1]
            expected = digest(MODELS[hero])
            if label != "base":
                arm, seed = label.split("-")
                train = root / "training" / seed / arm
                job = json.loads((train / "job.json").read_text())
                rows = (train / "stages.jsonl").read_text().splitlines()
                if job["sha256"] != expected or job["seed"] != int(seed) or job["arm"] != arm:
                    raise ValueError(f"Wrong training config for {label}")
                expected = json.loads(rows[int(stage) - 1])["sha256"]
            with path.open(newline="") as f:
                games = list(csv.DictReader(f))
            if any(
                r["sha256"] != expected or r["model"] != label or r["strategy"] != "keys"
                for r in games
            ):
                raise ValueError(f"Wrong weights for {label}")
            yield summary(f"stage{stage}", label, games, None if label == "base" else before)
            if label.startswith("ladder-"):
                other = path.with_name(path.name.replace("-ladder-", "-direct-"))
                with other.open(newline="") as f:
                    direct = list(csv.DictReader(f))
                yield summary(f"vs-direct{stage}", label, games, direct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/ascension"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    rows = [
        *browser(args.root, "live", "search", args.replay),
        *browser(args.root, "holdout", "confirmation", args.replay),
        *ppo(args.root),
    ]
    with (args.root / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} summaries")


if __name__ == "__main__":
    main()
