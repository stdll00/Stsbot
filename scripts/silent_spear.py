"""Evaluate A0 Silent Shield and Spear search on paired, archived floor-54 starts."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import replay_episodes, replay_games

from scripts import silent_credit_eval as credit
from scripts.ascension_search import entry
from scripts.play_browser import play
from scripts.seed_pages import bundle_students
from scripts.silent_ascent import Choices
from stsbot.a20.compare import mcnemar
from stsbot.a20.environment import Runs, config_for
from stsbot.cli import positive

SOURCE = Path("experiments/silent-summit")
DEST = Path("experiments/silent-plans/spear")
SEED = 681237


def starts(n):
    data = credit.panel(SOURCE, "fast-rest_draft_craft", 0, SEED, 1024, None)
    rows = [r for r in data if r["floor"] >= 54]
    if not 0 < n <= len(rows):
        raise ValueError(f"Expected 1 to {len(rows)} floor-54 entries")
    return rows[:n]


def run(row):
    gate = entry(row, 54, credit.schema)
    prefix = row["actions"][:gate]

    def wrap(game, policy):
        rule = Choices(game.schema, "rest_draft_craft")

        def choose(obs):
            result = policy(obs)
            if "keyGuard" in result:
                return result
            old = credit.selected(obs, result)
            action = rule.choose(obs, old)
            return {"guide": action} if old != action else result

        return choose

    record = {"index": row["index"], "game_seed": row["game_seed"], "gate": gate}
    for arm in ("base", "spear"):
        release = credit.control
        if arm == "spear":
            release = dict(release, search=dict(release["search"], spearSearch=True))
        stats, moves = play(
            int(row["game_seed"]),
            release,
            credit.directory,
            credit.load,
            ascension=0,
            start_floor=54,
            prefix=prefix,
            wrap=wrap,
        )
        record[arm] = dict(stats, suffix=[int(a) for _, a in moves[gate:]])
    return record


def generate(rows, path, workers):
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        bundle_students(folder)
        with ExitStack() as stack, gzip.open(path, "wt", encoding="utf8") as out:
            if workers == 1:
                credit.initialize(folder, None)
                records = map(run, rows)
            else:
                pool = stack.enter_context(
                    ProcessPoolExecutor(
                        max_workers=workers, initializer=credit.initialize, initargs=(folder, None)
                    )
                )
                records = pool.map(run, rows)
            for i, record in enumerate(records, start=1):
                print(json.dumps(record, separators=(",", ":")), file=out, flush=True)
                if i % 4 == 0 or i == len(rows):
                    print(f"{i}/{len(rows)}", flush=True)


def verify_arm(game, row, gate, arm):
    """Replay from Neow, including the original decisions before the paired fork."""
    schema = game.schema
    actions = row["actions"][:gate] + arm["suffix"]
    size = len(actions)
    obs = schema.alloc_rows(size, tables=("scalars", "potions", "mask"))
    args = config_for("silent", ascension=0), [int(row["game_seed"])], actions, [0, size]
    check = replay_games(*args, None, obs, num_threads=1)
    if (
        check["status"][0]
        or check["t"][0] != size
        or not check["terminated"][0]
        or check["truncated"][0]
        or not obs["mask"][np.arange(size), actions].all()
    ):
        raise ValueError("Illegal or incomplete branch")
    last = replay_episodes(*args, [size - 1], num_threads=1)[0][0]
    game.env.load_episode(0, last)
    if not game.step([actions[-1]])["terminated"][0] or any(
        arm[k] != v for k, v in game.result(0).items()
    ):
        raise ValueError("Inconsistent outcome")
    states = obs["scalars"]
    indices = np.flatnonzero(states[:, schema.col("scalars", "floor")] == 55)
    hp = potions = None
    if len(indices):
        hp = int(states[indices[0], schema.col("scalars", "hp")])
        slots = obs["potions"][indices[0], :, schema.col("potions", "potion_id")]
        potions = int((slots > 0).sum())
    if (hp, potions) != (arm["heart_start_hp"], arm["heart_start_potions"]):
        raise ValueError("Inconsistent Heart entry")


def verify(rows, pairs):
    game = Runs(1, 0, character="silent", ascension=0)
    for row, pair in zip(rows, pairs, strict=True):
        if (
            pair["index"] != row["index"]
            or pair["game_seed"] != row["game_seed"]
            or pair["gate"] != entry(row, 54, game.schema)
        ):
            raise ValueError("Mismatched Spear entry")
        for arm in ("base", "spear"):
            verify_arm(game, row, pair["gate"], pair[arm])


def summarize(pairs):
    def comparison(metric):
        values = [(metric(p["base"]), metric(p["spear"])) for p in pairs]
        gain = values.count((False, True))
        loss = values.count((True, False))
        return {
            "base": sum(a for a, _ in values),
            "spear": sum(b for _, b in values),
            "gain": gain,
            "loss": loss,
            "p": float(f"{mcnemar(gain, loss):.8g}"),
        }

    hp = [
        p["spear"]["heart_start_hp"] - p["base"]["heart_start_hp"]
        for p in pairs
        if all(p[arm]["heart_start_hp"] is not None for arm in ("base", "spear"))
    ]
    return {
        "seed": SEED,
        "pairs": len(pairs),
        "heart": comparison(lambda arm: arm["heart_start_hp"] is not None),
        "kill": comparison(lambda arm: bool(arm["heart_killed"])),
        "both_reached": len(hp),
        "mean_hp_change_on_both": round(sum(hp) / len(hp), 3) if hp else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=positive, default=96)
    parser.add_argument("--workers", type=positive, default=2)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    rows = starts(args.starts)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / f"pairs-{SEED}-{args.starts}.jsonl.gz"
    source = path
    if not source.exists():
        source = path.with_suffix(".tmp")
        generate(rows, source, args.workers)
    with gzip.open(source, "rt", encoding="utf8") as f:
        pairs = list(map(json.loads, f))
    verify(rows, pairs)
    if source != path:
        source.replace(path)
    result = json.dumps(summarize(pairs), indent=2)
    report = path.with_name(f"pairs-{SEED}-{args.starts}.json")
    report.write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
