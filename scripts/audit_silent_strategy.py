"""Audit the Silent deck proposals on archived bot offers, forking only changed picks.

Run on games.jsonl.gz (wave7 sessions) and matches.csv (same-seed human offers).
This diagnostic accepts every pivot suggestion unconditionally, with one isolated
change per fork. It measures neither actual LLM decisions nor the default "ok" reply.
Human labels are used for reporting only. The forks are not independent games.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts.silent_copilot_policy import Policy
from stsbot.a20.copilot_strategy import pivot
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def start(record):
    return Runs(1, 2026, [int(record["game_seed"])], "silent", ascension=20)


def branch(record, step, move):
    game = start(record)
    for action in record["actions"][:step]:
        game.step([action])
    policy = Policy(game)
    while not game.step([move])["terminated"][0]:
        move, _ = policy.suggest()
    return game.result(0)


def options(obs, schema):
    choices = {}
    for a in np.flatnonzero(obs["mask"]):
        if VERB[a] == "SELECT_CARD":
            c = obs["cards"][SOURCE[a]]
            choices[a] = CARDS[c[0]] + (f"+{c[4]}" if c[4] else "")
        elif VERB[a] == "SKIP":
            choices[a] = "SKIP"
        elif (
            VERB[a] == "CHOOSE_OPTION"
            and schema.enums["option_kind"][obs["options"][SOURCE[a], 0]] == "SINGING_BOWL"
        ):
            choices[a] = "Singing Bowl"
    return choices


def replay(record, matches):
    game = start(record)
    s = game.schema
    policy = Policy(game)
    if policy.model_id != record["model_id"]:
        raise ValueError("Unexpected policy")
    offers = {r["step"]: r for r in record["card_choices"]}
    if record["ascension"] != 20 or record["character"] != "silent":
        raise ValueError("Expected Silent A20")
    for step, old in enumerate(record["actions"]):
        if step in offers:
            offer = offers.pop(step)
            obs = {k: v[0] for k, v in game.observe().items()}
            state = obs["scalars"]
            names = options(obs, s)
            cards = sorted(name for a, name in names.items() if VERB[a] == "SELECT_CARD")
            if (
                state[s.col("scalars", "decision_kind")] != s.code("decision_kind", "CARD_REWARD")
                or state[s.col("scalars", "floor")] != offer["floor"]
                or state[s.col("scalars", "act")] != offer["act"]
                or cards != sorted(offer["offered"])
                or names[old] != offer["picked"]
            ):
                raise ValueError(f"Invalid offer at {step}")
            suggested, scores = policy.suggest()
            if suggested != old:
                raise ValueError(f"Baseline recommendation mismatch at {step}")
            review = pivot(obs, s, old)
            new = review["proposal"] if review else old
            if new not in names:
                raise ValueError(f"Illegal proposal at {step}")
            match = matches.pop((record["index"], step), None)
            if match and (
                match["game_seed"] != record["game_seed"]
                or int(match["floor"]) != offer["floor"]
                or json.loads(match["offered"]) != cards
                or match["bot_pick"] != names[old]
            ):
                raise ValueError(f"Mismatched human offer at {step}")
            end = branch(record, step, new) if old != new else record
            yield {
                "i": record["index"],
                "game_seed": record["game_seed"],
                "step": step,
                "act": offer["act"],
                "floor": offer["floor"],
                "offered": cards,
                "human": match["human_pick"] if match else "",
                "raw": names.get(max(scores, key=scores.get), "potion"),
                "before": names[old],
                "after": names[new],
                "review": int(bool(review)),
                "changed": int(old != new),
                "before_floor": record["floor"],
                "after_floor": end["floor"],
                "delta": end["floor"] - record["floor"],
                "before_win": record["heart_killed"],
                "after_win": end["heart_killed"],
            }
        if bool(game.step([old])["terminated"][0]) != (step == len(record["actions"]) - 1):
            raise ValueError(f"Unexpected terminal state at {step}")
    if offers or any(v != record[k] for k, v in game.result(0).items()):
        raise ValueError("Baseline replay mismatch")


def progress(changed):
    return {
        "farther": sum(r["delta"] > 0 for r in changed),
        "same": sum(r["delta"] == 0 for r in changed),
        "shorter": sum(r["delta"] < 0 for r in changed),
    }


def summarize(rows):
    matched = [r for r in rows if r["human"]]
    changed = [r for r in rows if r["changed"]]
    report = dict(
        offers=len(rows),
        reviews=sum(r["review"] for r in rows),
        matched=len(matched),
        changed=len(changed),
        changed_seeds=len({r["game_seed"] for r in changed}),
        agreed_before=sum(r["before"] == r["human"] for r in matched),
        agreed_after=sum(r["after"] == r["human"] for r in matched),
        **progress(changed),
        **{k: sum(r[k] for r in changed) for k in ("before_win", "after_win")},
    )
    for card in ("Acrobatics", "Terror"):
        report[card] = {
            "switch_to": progress([r for r in changed if r["after"].split("+")[0] == card])
        }
        for key, group in (("all", rows), ("matched_act1", [r for r in matched if r["act"] == 1])):
            seen = [r for r in group if card in {c.split("+")[0] for c in r["offered"]}]
            columns = (
                ("raw", "before", "after") if key == "all" else ("human", "raw", "before", "after")
            )
            report[card][key] = dict(
                offered=len(seen),
                reviews=sum(r["review"] for r in seen),
                **{k: sum(r[k].split("+")[0] == card for r in seen) for k in columns},
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with (args.pair / "matches.csv").open(encoding="utf-8-sig", newline="") as f:
        matches = {(int(r["i"]), int(r["step"])): r for r in csv.DictReader(f)}
    rows = []
    with gzip.open(args.pair / "games.jsonl.gz", "rt", encoding="utf8") as games:
        for line in games:
            rows.extend(replay(json.loads(line), matches))
    if matches or not rows:
        raise ValueError("Missing games or offers")
    report = json.dumps(summarize(rows), indent=2)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf8")
    with (args.output / "offers.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, offered=json.dumps(row["offered"])))
    print(report)


if __name__ == "__main__":
    main()
