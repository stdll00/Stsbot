"""Compare paired Silent A0 archives and optionally replay every decision."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_episodes, replay_games, train_seed, vocab_names

from scripts.silent_ascent_report import compare
from scripts.silent_credit_eval import cleared
from scripts.silent_summit import read
from stsbot.a20.environment import Runs, config_for
from stsbot.cli import seed_value


def check_log(row, mask):
    used = set()
    for key in ("moves", "combat", "rescue", "tempo"):
        previous = -1
        for t, old, new in row.get("interventions", {}).get(key, []):
            if (
                any(type(v) is not int for v in (t, old, new))
                or not previous < t < len(mask)
                or t in used
                or not 0 <= old < mask.shape[1]
                or not mask[t, old]
                or old == new
                or row["actions"][t] != new
            ):
                raise ValueError(f"Bad {key} intervention at game {row['index']}, step {t}")
            previous = t
            used.add(t)
    # Browser changes count searches. Unbranched training screens store only a total.
    if (
        "searches" not in row
        and "interventions" in row
        and row.get("changes", len(used)) != len(used)
    ):
        raise ValueError(f"Wrong change count at game {row['index']}")


def check_fork(row, control, floor, start):
    if control["floor"] < floor:
        # Only the archive label may change outside the selected fights.
        if {**row, "variant": None} != {**control, "variant": None}:
            raise ValueError(f"Changed nonentrant {row['index']}")
        return

    def prefix(run, key):
        return [v for v in run.get("interventions", {}).get(key, []) if v[0] < start]

    if (
        start is None
        or row.get("fork") != start
        or row["actions"][:start] != control["actions"][:start]
        or any(
            prefix(row, key) != prefix(control, key)
            for key in ("moves", "combat", "rescue", "tempo")
        )
    ):
        raise ValueError(f"Wrong floor {floor} prefix at game {row['index']}")


def verify_runs(rows, control=None, fork=None, *, ascension=0):
    game = Runs(1, 0, character="silent", ascension=ascension)
    schema = game.schema
    s = {c.name: c.offset for c in schema["scalars"].columns}
    potion = schema.col("potions", "potion_id")
    encounters = ("", *vocab_names()["encounter"])
    bosses = {"33": {}, "50": {}}
    interventions = Counter()
    for first in range(0, len(rows), 32):
        group = rows[first : first + 32]
        offsets = np.cumsum([0] + [len(r["actions"]) for r in group])
        actions = [a for r in group for a in r["actions"]]
        if any(type(a) is not int for a in actions) or np.any(np.diff(offsets) == 0):
            raise ValueError("Expected nonempty action lists of integers")
        args = (
            config_for("silent", ascension=ascension),
            [int(r["game_seed"]) for r in group],
            actions,
            offsets,
        )
        obs = schema.alloc_rows(len(actions), tables=("scalars", "mask", "potions"))
        result = replay_games(*args, None, obs, num_threads=2)
        if (
            result["status"].any()
            or result["truncated"].any()
            or not result["terminated"].all()
            or not np.array_equal(result["t"], np.diff(offsets))
            or not obs["mask"][np.arange(len(actions)), actions].all()
        ):
            raise ValueError(f"Invalid or incomplete replay in batch starting at {first}")
        # replay_games has no terminal observation. Apply each final action on
        # the restored state to recover the engine's complete episode statistics.
        last, _ = replay_episodes(*args, np.diff(offsets) - 1, num_threads=2)
        for i, row in enumerate(group):
            game.env.load_episode(0, last[i])
            if not game.step([row["actions"][-1]])["terminated"][0] or any(
                row[k] != v for k, v in game.result(0).items()
            ):
                raise ValueError(f"Wrong terminal stats at game {row['index']}")
            part = slice(offsets[i], offsets[i + 1])
            st = obs["scalars"][part]
            levels = st[:, s["floor"]]
            check_log(row, obs["mask"][part])
            for key in ("moves", "combat"):
                interventions[key] += len(row.get("interventions", {}).get(key, []))
            for key in ("rescue", "tempo"):
                if key in row.get("interventions", {}):
                    interventions[key] += len(row["interventions"][key])
            if "heart_start_hp" in row:
                at = np.flatnonzero(levels == (56 if ascension == 20 else 55))
                heart = (
                    (
                        int(st[at[0], s["hp"]]),
                        int((obs["potions"][part][at[0], :, potion] > 0).sum()),
                    )
                    if len(at)
                    else (None, None)
                )
                if heart != (row["heart_start_hp"], row["heart_start_potions"]):
                    raise ValueError(f"Wrong Heart entrance at game {row['index']}")
            for floor in (33, 50):
                at = np.flatnonzero(levels == floor)
                start = int(at[0]) if len(at) else None
                if floor == fork and control is not None:
                    check_fork(row, control[first + i], floor, start)
                if start is not None:
                    name = encounters[st[start, s["act_boss_id"]]]
                    counts = bosses[str(floor)].setdefault(name, {"arrivals": 0, "wins": 0})
                    counts["arrivals"] += 1
                    counts["wins"] += int(row["act"] >= 3 if floor == 33 else cleared(row))
    return {"bosses": bosses, "logged_interventions": dict(interventions)}


def report(paths, seed, *, screen=False, verify=False, fork=None):
    verify = verify or fork is not None
    data = {"seed": seed, "screen": screen, "verified": verify, "fork": fork, "arms": {}}
    control = None
    for path in paths:
        key = path.name.removesuffix(".jsonl.gz")
        if key in data["arms"]:
            raise ValueError(f"Duplicate archive name {key}")
        rows = read(path)
        for i, row in enumerate(rows):
            expected = train_seed(seed, i, 0) if screen else eval_seed(seed, i)
            if (
                int(row["game_seed"]) != expected
                or row.get("seed", seed) != seed
                or row.get("character", "silent") != "silent"
            ):
                raise ValueError(f"Wrong seed or character in {key} at game {i}")
        arm = compare(rows, control if control is not None else rows)
        if verify:
            arm.update(verify_runs(rows, control, fork))
        if control is None:
            control = rows
        data["arms"][key] = arm
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--fork", type=int, choices=(33, 50), help="Require an exact boss fork (implies --verify)"
    )
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    paths = [args.control, *args.candidates]
    if args.save and args.save.resolve() in {p.resolve() for p in paths}:
        parser.error("Choose a different file for the report")
    data = report(paths, args.seed, screen=args.screen, verify=args.verify, fork=args.fork)
    text = json.dumps(data, indent=2, allow_nan=False)
    if args.save:
        args.save.write_text(text + "\n", encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
