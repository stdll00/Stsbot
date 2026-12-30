"""Compare two copilot policies from identical, independently replayable Heart entries."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import torch

from scripts.ascension_replay import replay
from scripts.silent_copilot import current
from scripts.silent_copilot_policy import Policy
from scripts.silent_deck_heart import start_game
from scripts.silent_forecast import write_rows
from scripts.silent_heart_starts import ROOT, extra_starts, heart_start, starts
from stsbot.a20.compare import mcnemar
from stsbot.a20.copilot_view import action_name
from stsbot.cli import positive

DATA = ROOT / "experiments/silent-heart"
ARMS = ("base", "heart")


def entries():
    for source, cohort, seed, count in (
        ("experiments/silent-deck/deck.jsonl.gz", "dev", 943273, 4096),
        ("experiments/silent-heart/fresh.jsonl.gz", "new", 965803, 16384),
        ("experiments/silent-heart/final.jsonl.gz", "final", 965807, 32768),
    ):
        with gzip.open(ROOT / source, "rt", encoding="utf8") as f:
            for i, row in zip(range(count), map(json.loads, f), strict=True):
                if (row["index"], row["seed"], row["variant"]) != (i, seed, "deck"):
                    raise ValueError(f"Incorrect panel at {source}:{i}")
                if row["floor"] >= 56:
                    yield heart_start(row, source, cohort)
    yield from starts()
    yield from extra_starts()


def play(row, arm):
    start = row["start"]
    game = start_game(row, start)
    policy = Policy(game, tactics=True, deck=True, heart=arm == "heart")
    actions = row["actions"][:start]
    turns, plans = [], []
    while True:
        obs = current(game)
        step = len(actions)
        move, _ = policy.suggest()
        turn = int(obs["scalars"][game.schema.col("scalars", "turn")])
        if not turns or turns[-1]["turn"] != turn:
            turns.append(
                {
                    "step": step,
                    "turn": turn,
                    "hp": int(obs["scalars"][game.schema.col("scalars", "hp")]),
                    "enemy_hp": int(obs["monsters"][0, game.schema.col("monsters", "hp")]),
                    "actions": [],
                }
            )
        turns[-1]["actions"].append(action_name(obs, game.schema, move))
        if policy.last_heart_plan is not None:
            plans.append(dict(step=step, **policy.last_heart_plan))
        actions.append(move)
        if game.step([move])["terminated"][0]:
            break
    record = {
        k: row[k]
        for k in (
            "character",
            "seed",
            "game_seed",
            "index",
            "cohort",
            "source",
            "start",
            "heart_start_hp",
            "heart_start_potions",
        )
    }
    record.update(
        arm=arm,
        model_id=policy.model_id,
        actions=actions,
        turns=turns,
        heart_plans=plans,
        **game.result(0),
    )
    if not replay(record)["heart_reached"]:
        raise ValueError("Expected a full Heart replay")
    return record


def pair(row):
    return {arm: play(row, arm) for arm in ARMS}


def comparison(source, arms):
    base, heart = (arms[a] for a in ARMS)
    for arm, record in arms.items():
        step = source["start"]
        if (
            arm != record["arm"]
            or record["game_seed"] != source["game_seed"]
            or record["start"] != step
            or record["actions"][:step] != source["actions"][:step]
        ):
            raise ValueError("Mismatched Heart entry")
    plans = heart["heart_plans"]
    return {
        "cohort": source["cohort"],
        "seed": source["seed"],
        "index": source["index"],
        "game_seed": source["game_seed"],
        "start": source["start"],
        "hp": source["heart_start_hp"],
        "potions": source["heart_start_potions"],
        "archive": source["heart_killed"],
        "base": base["heart_killed"],
        "heart": heart["heart_killed"],
        "hp_left": heart["hp"],
        "actor_wins": plans[0]["actor_wins"] if plans else None,
        "base_turns": len(base["turns"]),
        "heart_turns": len(heart["turns"]),
        "checks": len(plans),
        "changed": sum(p["pick"] != p["prior"] for p in plans),
        "nodes": sum(p["nodes"] for p in plans),
    }


def summary(rows):
    result = {
        "starts": len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("archive", "base", "heart", "checks", "changed", "nodes")
        },
    }
    for key in ("archive", "base"):
        changes = [r["heart"] - r[key] for r in rows]
        a, b = changes.count(1), changes.count(-1)
        result[key + "_comparison"] = {"gained": a, "lost": b, "p": mcnemar(a, b)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=positive, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = list(entries())
    if len({r["game_seed"] for r in sources}) != len(sources):
        raise ValueError("Duplicate Heart starts")
    rows, logs = [], []
    with ProcessPoolExecutor(
        args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for source, arms in zip(sources, pool.map(pair, sources), strict=True):
            row = comparison(source, arms)
            logs.append(arms)
            rows.append(row)
            print(
                len(rows),
                len(sources),
                row["cohort"],
                row["index"],
                row["archive"],
                row["base"],
                row["heart"],
                flush=True,
            )
    for arm in ARMS:
        write_rows(DATA / f"{arm}.jsonl.gz", (r[arm] for r in logs))
    with (DATA / "paired.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {}
    for panel in ("dev", "new", "archive58", "final", "extra"):
        members = [
            r
            for r in rows
            if (
                r["cohort"] not in ("dev", "new", "extra", "final")
                if panel == "archive58"
                else r["cohort"] == panel
            )
        ]
        report[panel] = summary(members)
    text = json.dumps(report, indent=2)
    (DATA / "summary.json").write_text(text + "\n", encoding="utf8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
