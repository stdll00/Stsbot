"""Evaluate the successive shop and deck changes that led to each Silent clear."""

import argparse
import gzip
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, replay_episodes

from scripts.silent_ascent import Choices
from scripts.silent_credit_eval import cleared
from scripts.silent_credit_train import Simulator
from scripts.silent_summit import read
from scripts.silent_summit_credit import simulate
from stsbot.a20.environment import config_for
from stsbot.a20.tactics import CARDS, SOURCE, VERB
from stsbot.cli import positive, seed_value


def milestones(row):
    return [int(row["act"] >= 2), int(row["act"] >= 3), int(cleared(row))]


def label(schema, view, a):
    if VERB[a] == "SELECT_CARD":
        return CARDS[view["cards"][SOURCE[a], 0]]
    if VERB[a] == "CHOOSE_OPTION":
        return schema.enums["option_kind"][view["options"][SOURCE[a], 0]]
    return str(VERB[a])


def changes(schema, before, after, cases):
    cfg = config_for("silent", ascension=0)
    policy = Choices(schema, "craft")
    purpose = schema.col("scalars", "select_purpose")
    floor = schema.col("scalars", "floor")
    shop = schema.code("decision_kind", "SHOP")
    for source, row in zip(before, after, strict=True):
        if source["game_seed"] != row["game_seed"]:
            raise ValueError("Unpaired craft runs")
        actions = row["actions"]
        if source["actions"] == actions:
            continue
        first = next(
            (i for i, (a, b) in enumerate(zip(source["actions"], actions)) if a != b), None
        )
        if first is None:
            raise ValueError("Incomplete paired action sequence")
        ep = replay_episodes(
            cfg, [int(row["game_seed"])], actions, [0, len(actions)], [first], num_threads=1
        )[0][0]
        outcomes = [milestones(source)]
        steps = []
        pos = first
        for t, old, new in row["interventions"]["moves"]:
            if t < first:
                continue
            for move in actions[pos:t]:
                if ep.step(move):
                    raise ValueError("Intervention after game end")
            pos = t
            view = {k: v[0] for k, v in ep.observation().items()}
            s = view["scalars"]
            kind = s[policy.kind]
            if kind not in policy.policies:
                continue
            if (
                old == new
                or new != actions[t]
                or not 0 <= old < len(view["mask"])
                or not view["mask"][old]
                or policy.choose(view, old) != new
            ):
                raise ValueError("Unreproducible change")
            if steps:
                outcomes.append(None)
                yield ep, old, outcomes, len(steps)
            elif first != t or old != source["actions"][t]:
                raise ValueError("Unexplained first change")
            category = "SHOP" if kind == shop else schema.enums["select_purpose"][s[purpose]]
            steps.append(
                [t, int(s[floor]), category, label(schema, view, old), label(schema, view, new)]
            )
        if not steps:
            raise ValueError("No craft intervention")
        outcomes.append(milestones(row))
        cases.append({"index": row["index"], "steps": steps, "outcomes": outcomes})


def summarize(cases):
    by_kind = {}
    for row in cases:
        for (_, _, kind, _, new), (a, b) in zip(
            row["steps"], pairwise(row["outcomes"]), strict=True
        ):
            if kind == "SHOP":
                kind = "PURGE" if new == "SHOP_PURGE" else "BUY"
            entry = by_kind.setdefault(kind, {"n": 0, "gain": [0] * 3, "loss": [0] * 3})
            entry["n"] += 1
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                entry["gain"][i] += int(y > x)
                entry["loss"][i] += int(y < x)
    return by_kind


def fit_early(cases):
    """Learn when to leave an Act I shop choice to the original policy.

    Count distinct runs for support, including changes whose outcome did not
    flip. Keep the heuristic on rare proposals and ties.
    """
    groups = {}
    for row in cases:
        for (_, floor, kind, _, new), (a, b) in zip(
            row["steps"], pairwise(row["outcomes"]), strict=True
        ):
            if kind != "SHOP" or floor >= 17:
                continue
            ids, gain = groups.setdefault(new, (set(), np.zeros(3, dtype=int)))
            ids.add(row["index"])
            gain += np.subtract(b, a)
    stats = {}
    for name, (ids, gain) in sorted(groups.items()):
        score = int(gain @ [2, 3, 10])
        stats[name] = {"runs": len(ids), "net": gain.tolist(), "score": score}
    veto = [name for name, d in stats.items() if d["runs"] >= 50 and d["score"] < 0]
    return {"stats": stats, "veto": veto}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fit", type=Path, help="Save the early shop policy learned on this panel")
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--batch", type=positive, default=768)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dest.resolve() in (args.source.resolve(), args.candidate.resolve()):
        parser.error("Choose a separate attribution archive")
    if args.fit and args.fit.resolve() in {
        args.source.resolve(),
        args.candidate.resolve(),
        args.dest.resolve(),
    }:
        parser.error("Choose a separate policy file")
    torch.set_num_threads(1)
    before, after = read(args.source), read(args.candidate)
    if any(eval_seed(args.seed, i) != int(r["game_seed"]) for i, r in enumerate(before)):
        raise ValueError("Unexpected panel")
    sim = Simulator(args)
    cases = []
    pending = changes(sim.game.schema, before, after, cases)
    simulate(sim, pending, rule=Choices(sim.game.schema, "rest_draft"), outcome=milestones)
    totals = summarize(cases)
    difference = sum(
        (np.subtract(v["gain"], v["loss"]) for v in totals.values()), np.zeros(3, dtype=int)
    )
    if not np.array_equal(
        difference,
        np.sum(list(map(milestones, after)), 0) - np.sum(list(map(milestones, before)), 0),
    ):
        raise ValueError("Inconsistent attribution")
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    body = json.dumps({"by_kind": totals, "cases": cases}, separators=(",", ":")).encode()
    args.dest.write_bytes(gzip.compress(body, mtime=0))
    if args.fit:
        policy = {"panel_seed": args.seed, **fit_early(cases)}
        args.fit.parent.mkdir(exist_ok=True, parents=True)
        args.fit.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf8")
    print(len(cases), totals)


if __name__ == "__main__":
    main()
