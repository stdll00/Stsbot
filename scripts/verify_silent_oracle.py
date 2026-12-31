"""Verify the stored Silent A20H winning lines and rebuild the paired experiment summary."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games

from scripts.silent_oracle import CFG, ROOT, Pilot, read, seeds
from scripts.silent_oracle_search import trace
from stsbot.a20.environment import Runs
from stsbot.a20.tactics import LAYOUT, SOURCE, VERB

DATA = Path("experiments/silent-oracle")
FLOORS = (17, 33, 34, 50, 51, 55, 56, 57)


def summarize(rows):
    return {
        "games": len(rows),
        "mean_floor": sum(r["floor"] for r in rows) / len(rows),
        "floors": {str(f): sum(r["floor"] >= f for r in rows) for f in FLOORS},
        "wins": sum(r["heart_killed"] for r in rows),
    }


def compare(before, after):
    a = {x["index"]: x for x in before}
    b = {x["index"]: x for x in after}
    if (
        len(a) != len(before)
        or len(b) != len(after)
        or a.keys() != b.keys()
        or any(a[i]["seed"] != b[i]["seed"] for i in a)
    ):
        raise ValueError("Unpaired seeds")
    return dict(
        **summarize(after),
        changed=sum(a[i]["actions"] != b[i]["actions"] for i in a),
        gained_lost={
            str(f): [
                sum(a[i]["floor"] < f <= b[i]["floor"] for i in a),
                sum(b[i]["floor"] < f <= a[i]["floor"] for i in a),
            ]
            for f in FLOORS
        },
    )


def equivalent(pilot, obs, t, left, right):
    # Batch shape can break a tie between copies of the same card.
    if (
        VERB[left] not in ("PLAY", "SELECT_CARD")
        or VERB[left] != VERB[right]
        or LAYOUT["tgt_row"][left] != LAYOUT["tgt_row"][right]
    ):
        return False
    pos = pilot.game.schema.col("cards", "pos")
    a, b = obs["cards"][t, [SOURCE[left], SOURCE[right]]]
    if not np.array_equal(np.delete(a, pos), np.delete(b, pos)):
        return False
    ids, scores = pilot.student.scores({k: v[t : t + 1] for k, v in obs.items()})
    return abs(float(scores[ids == left][0] - scores[ids == right][0])) < 1e-4


def fresh_run(r):
    """Only the two stated rewards are overridden. Never consult the recorded combat moves."""
    pilot = Pilot([int(r["seed"])])
    changes = {c[0]: c for c in r["changes"]}
    if len(changes) != 2 or any(c[1] != "CARD_REWARD" for c in changes.values()):
        raise ValueError("Expected exactly two reward changes")
    for t in range(3000):
        move = int(pilot.moves(np.array([True]))[0])
        if t in changes:
            _, _, floor, prior, change, *_ = changes[t]
            state = pilot.game.observe()["scalars"][0]
            if (
                move != prior
                or state[pilot.guard.s["floor"]] != floor
                or state[pilot.guard.s["decision_kind"]] != pilot.view.reward
            ):
                raise ValueError("Reward mismatch")
            move = change
        if pilot.game.step([move])["terminated"][0]:
            result = pilot.game.result(0)
            if not result["heart_killed"] or t < max(changes):
                raise ValueError(result)
            print("fresh inference", result)
            return
    raise ValueError("No terminal")


def verify(pilot, r):
    game = pilot.game
    schema = game.schema
    n = len(r["actions"])
    if int(r["seed"]) != seeds("train", 512)[r["index"]]:
        raise ValueError("Wrong seed")
    obs = trace(schema, r, [k for k in schema.obs_tables if k not in ("mask", "scalars")])
    changes = {c[0]: c for c in r.get("changes", [])}
    overrides = []
    for start in range(0, n, 64):
        size = min(n - start, 64)
        for k, v in game.observe().items():
            v[:size] = obs[k][start : start + size]
        active = np.arange(64) < size
        predicted = pilot.moves(active)
        for j in range(size):
            t = start + j
            actual = r["actions"][t]
            if predicted[j] != actual:
                kind = schema.enums["decision_kind"][
                    obs["scalars"][t, pilot.guard.s["decision_kind"]]
                ]
                floor = int(obs["scalars"][t, pilot.guard.s["floor"]])
                if t not in changes and equivalent(pilot, obs, t, int(predicted[j]), actual):
                    continue
                if t not in changes or changes[t][:5] != [
                    t,
                    kind,
                    floor,
                    int(predicted[j]),
                    actual,
                ]:
                    raise ValueError(
                        ("Unexplained intervention", r["index"], t, kind, int(predicted[j]), actual)
                    )
                overrides.append(t)
    if sorted(changes) != overrides:
        raise ValueError("Redundant override")
    # Independently play the complete sequence from Neow and check episode statistics.
    replay = Runs(1, 2026, [int(r["seed"])], "silent")
    for t, m in enumerate(r["actions"]):
        if bool(replay.step([m])["terminated"][0]) != (t == n - 1):
            raise ValueError("Terminal mismatch")
    if any(r[k] != v for k, v in replay.result(0).items()):
        raise ValueError("Result mismatch")
    print("verified", r["index"], n, overrides, r["floor"], r["hp"])


def audit(schema, rows):
    """Replay natural games only. Hypothetical worlds require their separate draw seeds."""
    for start in range(0, len(rows), 64):
        group = rows[start : start + 64]
        actions = [r["actions"] for r in group]
        offsets = np.cumsum([0] + [len(a) for a in actions])
        wanted = np.zeros(offsets[-1], np.uint8)
        wanted[offsets[1:] - 1] = 1
        obs = schema.alloc_rows(len(group), ["mask", "scalars"])
        check = replay_games(
            CFG,
            [int(r["seed"]) for r in group],
            np.concatenate(actions),
            offsets,
            wanted,
            obs,
            num_threads=3,
        )
        for i, r in enumerate(group):
            if (
                check["status"][i]
                or not check["terminated"][i]
                or check["truncated"][i]
                or check["t"][i] != r["decisions"]
                or schema.enums["outcome"][check["outcome"][i]] != r["outcome"]
                or r["ascension"] != 20
                or r["start_floor"] != 0
                or r["illegal_actions"]
                or bool(r["heart_killed"]) != (r["floor"] == 57 and r["outcome"] == "VICTORY")
            ):
                raise ValueError(("Replay mismatch", r["index"]))
    print("replayed", len(rows))


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    train, test, cards0, cards1, late, second, fight, student, public, battle, contrasts = [
        read(ROOT / (name + ".gz"))
        for name in (
            "train",
            "test",
            "cards0",
            "cards1",
            "late",
            "second",
            "fight",
            "student",
            "public",
            "battle",
            "contrasts",
        )
    ]
    threat = read(ROOT / "threat.gz")
    schema = Runs(1, 2026, [1], "silent").schema
    audit(
        schema,
        train + test + cards0 + cards1 + late + second + fight + student + public + battle + threat,
    )
    for split, rows in [("train", train), ("test", test)]:
        if sorted(r["index"] for r in rows) != list(range(512)):
            raise ValueError("Incomplete panel")
        if [int(r["seed"]) for r in sorted(rows, key=lambda r: r["index"])] != seeds(split, 512):
            raise ValueError("Wrong split")
    if set(seeds("train", 512)) & set(seeds("test", 512)):
        raise ValueError("Overlap")
    cards = cards0 + cards1
    best = {r["index"]: r for r in train}
    for r in cards + late + second:
        if r["floor"] > best[r["index"]]["floor"]:
            best[r["index"]] = r
    actual = {r["index"]: r for r in test}
    actual.update({r["index"]: r for r in public})
    report = {
        "train": summarize(train),
        "fixed_oracle": compare(train, list(best.values())),
        "test": summarize(test),
        "student": compare(test, student),
        "public": compare(test, list(actual.values())),
        "battle": compare(test, battle),
        "branches": {
            name: summarize(rows)
            for name, rows in [
                ("cards", cards),
                ("late", late),
                ("second", second),
                ("fight", fight),
            ]
        },
    }
    report["contrast"] = {}
    for case in ("opening", "trade", "heart"):
        by_action = {}
        for row in contrasts:
            if row["case"] == case:
                by_action.setdefault(row["pick"], []).append(row)
        report["contrast"][case] = {str(k): summarize(v) for k, v in by_action.items()}
    plans = json.loads((ROOT / "plans.json").read_text(encoding="utf8"))
    report["future_forks"] = len(plans)
    report["different_offers"] = sum(
        len({tuple(v) for v in p["rewards"][::2] if v}) >= 2 for p in plans
    )
    openings = json.loads((ROOT / "openings.json").read_text(encoding="utf8"))
    report["opening_margins"] = {
        str(f): dict(Counter(p["margin"] for p in openings if p["floor"] == f))
        for f in (33, 50, 51, 55, 56)
    }
    report["threat"] = compare(test, threat)
    report["different_offers"] = int(report["different_offers"])
    (DATA / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    lines = [
        r for r in train + cards if r["index"] == 253 and (not r.get("changes") or r["floor"] == 56)
    ]
    lines.extend(r for r in second + fight if r["heart_killed"])
    with gzip.open(DATA / "lines.jsonl.gz", "wt", encoding="utf8") as f:
        for r in lines:
            print(json.dumps(r, separators=(",", ":")), file=f)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--infer", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare()
    torch.set_num_threads(1)
    pilot = Pilot(list(range(1, 65)))
    lines = read(DATA / "lines.jsonl.gz")
    if not any(
        r["heart_killed"]
        and len(r["changes"]) == 2
        and all(c[1] == "CARD_REWARD" for c in r["changes"])
        for r in lines
    ):
        raise ValueError("Missing fixed-combat win")
    for r in lines:
        verify(pilot, r)
        if args.infer and r["heart_killed"] and all(c[1] == "CARD_REWARD" for c in r["changes"]):
            fresh_run(r)


if __name__ == "__main__":
    main()
