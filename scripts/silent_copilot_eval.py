"""Reproduce the fixed --focus comparison. Both reviewers accept every proposal."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.silent_copilot import THREATS, advance, initial, restore, token
from scripts.silent_copilot_policy import Policy
from stsbot.a20.rescue import FAIRY, LIZARD
from stsbot.a20.tactics import VERB

SEED = 742963
RUNS = 108


def play(index, focus):
    log = initial(12 + index % 9, SEED, index, focus=focus)
    game = restore(log)
    policy = Policy(game)
    advance(game, log, policy)
    while "outcome" not in log:
        advance(game, log, policy, (token(log), "ok", "Matched evaluation"))
    return log


def resources(view):
    relics = view["relics"][0]
    pots = view["potions"][0, :, 1]
    return (
        int(np.count_nonzero(pots)),
        int(np.count_nonzero(pots == FAIRY)),
        int(np.count_nonzero((relics[:, 0] == LIZARD) & (relics[:, 2] == 0))),
    )


def verify_finishes(log):
    """Measure actual engine events on the accepted path, independently of the samples."""
    game = restore(initial(log["ascension"], log["seed"], log["index"]))
    s = {c.name: c.offset for c in game.schema["scalars"].columns}
    e = {c.name: c.offset for c in game.schema["events"].columns}
    starts = {r["step"]: r for r in log["finishes"]}
    reviews = {r["step"] for r in log["reviews"]}
    finished, returned = [], []
    start = None
    for step, action in enumerate(log["actions"]):
        if start is not None and step in reviews:
            returned.append([start, step])
            start = None
        if step in starts:
            if start is not None:
                raise ValueError("Overlapping forecasts")
            start = step
            line = starts[step]["forecast"]["line"]
        if start is not None:
            view = game.observe()
            before = resources(view)
            st = view["scalars"][0]
            if (
                st[s["turn"]] != starts[start]["turn"]
                or st[s["floor"]] != starts[start]["floor"]
                or step - start >= len(line)
                or line[step - start] != action
            ):
                raise ValueError(f"Unreviewed deviation at {log['index']}/{step}")
        out = game.step([action])
        if start is not None:
            events = out["events"][0]
            if (
                events[e["hp_lost"]]
                or events[e["death"]]
                or events[e["potions_used"]]
                or VERB[action] in ("USE_POTION", "DISCARD_POTION")
                or any(a < b for a, b in zip(resources(out), before, strict=True))
            ):
                raise ValueError(f"Unsafe finish at {log['index']}/{step}")
            if events[e["combat_won"]]:
                if step - start + 1 != len(line):
                    raise ValueError("Wrong forecast length")
                finished.append(start)
                start = None
    if start is not None or len(finished) + len(returned) != len(starts):
        raise ValueError("Unresolved finish")
    return finished, returned


def compare(base, focus):
    for field in (
        "model_id",
        "seed",
        "index",
        "ascension",
        "game_seed",
        "actions",
        "forced",
        "act",
        "floor",
        "outcome",
        "hp",
        "heart_killed",
        "illegal_actions",
    ):
        if base[field] != focus[field]:
            raise ValueError(f"Pair {base['index']} differs on {field}")
    for log in (base, focus):
        if log["illegal_actions"] or any(r["choice"] != r["proposal"] for r in log["reviews"]):
            raise ValueError("Expected legal play without intervention")
    old = {r["step"]: r["reason"] for r in base["reviews"]}
    new = {r["step"]: r["reason"] for r in focus["reviews"]}
    finished, returned = verify_finishes(focus)
    if (
        old.keys() - new.keys() != {r["step"] for r in focus["finishes"]}
        or new.keys() - old.keys() != {end for _, end in returned}
        or any(old[r["step"]] not in THREATS for r in focus["finishes"])
    ):
        raise ValueError("Unexplained difference in review steps")
    return {
        "index": base["index"],
        "ascension": base["ascension"],
        "game_seed": base["game_seed"],
        "steps": len(base["actions"]),
        "forced": len(base["forced"]),
        "floor": base["floor"],
        "heart_killed": base["heart_killed"],
        "base_reviews": len(old),
        "focus_reviews": len(new),
        "base_threats": sum(r in THREATS for r in old.values()),
        "finished": len(finished),
        "returned": len(returned),
        "finished_steps": json.dumps(finished),
        "returned_steps": json.dumps(returned),
        "actions_sha256": hashlib.sha256(bytes(base["actions"])).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/copilot/focus.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [compare(play(i, False), play(i, True)) for i in range(RUNS)]
    write_results(rows, args.output)


def write_results(rows, path):
    if [r["index"] for r in rows] != list(range(RUNS)):
        raise ValueError("Expected the entire cohort in index order")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
