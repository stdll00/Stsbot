"""Counterfactual continuations. All forks use the original game RNG."""

import argparse
import gzip
import random

import numpy as np
import torch
from sts_env import replay_games
from sts_env._native import EnvEpisode

from scripts.silent_oracle import CFG, ROOT, Pilot, play, read
from stsbot.a20.tactics import CARDS, SOURCE, VERB

OUTSIDE = {"MAP", "CARD_REWARD", "BOSS_RELIC", "SHOP", "CAMPFIRE", "EVENT", "DECK_SELECT"}
FIGHT = {"COMBAT_TURN", "HAND_SELECT", "GRID_SELECT", "CARD_CHOICE"}


def trace(schema, r, tables=()):
    a = r["actions"]
    obs = schema.alloc_rows(len(a), tables=["scalars", "mask", *tables])
    result = replay_games(CFG, [int(r["seed"])], a, [0, len(a)], None, obs, num_threads=1)
    if result["status"][0] or not result["terminated"][0]:
        raise ValueError(("Replay failed", r["seed"], result))
    return obs


def options(pilot, r, mode):
    schema = pilot.game.schema
    obs = trace(schema, r)
    kinds = schema.enums["decision_kind"]
    s = pilot.guard.s
    points = []
    for t in np.flatnonzero(obs["mask"].sum(1) > 1):
        state = obs["scalars"][t]
        f = int(state[s["floor"]])
        k = kinds[state[s["decision_kind"]]]
        if mode == "cards":
            if k != "CARD_REWARD" or f in (16, 33, 50, 51) or not 1 <= f <= 48:
                continue
        elif mode == "combat":
            if k not in FIGHT or f != r["floor"]:
                continue
        elif k not in OUTSIDE or f < max(1, r["floor"] - 18):
            continue
        points.append((int(t), k, f))
    return points


def alternatives(pilot, r, mode, cap, offset=0):
    rng = random.Random(int(r["seed"]) + offset)
    points = options(pilot, r, mode)
    if mode == "cards":
        points = [p for p in points if p[2] >= r["floor"] - 12] or points
        rng.shuffle(points)
    if not points:
        return
    a = r["actions"]
    parent = EnvEpisode(CFG, int(r["seed"]))
    prev = 0
    trials = []
    for t, k, f in sorted(points[:1] if mode == "cards" else points):
        for m in a[prev:t]:
            if parent.step(m):
                raise ValueError("early end")
        prev = t
        obs = {key: v[0] for key, v in parent.observation().items()}
        legal = [int(m) for m in np.flatnonzero(obs["mask"]) if not pilot.guard.restrict(obs, m)]
        if k == "CARD_REWARD":
            legal = [m for m in legal if VERB[m] in ("SELECT_CARD", "SKIP")]
        if k in ("SHOP", "CAMPFIRE", "EVENT", "MAP", "BOSS_RELIC"):
            legal = [m for m in legal if VERB[m] in ("CHOOSE_OPTION", "SELECT_CARD", "SKIP")]
        if a[t] not in legal:
            continue

        def label(m, k=k, obs=obs):
            if k == "CARD_REWARD":
                return CARDS[obs["cards"][SOURCE[m], 0]] if VERB[m] == "SELECT_CARD" else "skip"
            return str(VERB[m])

        for m in legal:
            if m == a[t]:
                continue
            change = [t, k, f, a[t], m, label(a[t]), label(m)]
            score = rng.random()
            if mode == "route":
                score += 0.45 * (f - r["floor"]) / 18 + 0.23 * (
                    k in ("CARD_REWARD", "MAP", "BOSS_RELIC")
                )
            trials.append((score, change))
    for _, change in sorted(trials, reverse=True)[:cap]:
        yield change


def jobs(pilot, parents, mode, cap, offset):
    for r in parents:
        changes = list(alternatives(pilot, r, mode, cap, offset))
        a = r["actions"]
        world = EnvEpisode(CFG, int(r["seed"]))
        prev = 0
        for change in sorted(changes):
            t = change[0]
            for m in a[prev:t]:
                if world.step(m):
                    raise ValueError("past terminal")
            prev = t
            history = [c for c in r.get("changes", []) if c[0] < t] + [change]
            row = {
                "index": r["index"],
                "seed": r["seed"],
                "actions": a[:t],
                "changes": history,
                "source_floor": r["floor"],
                "source_win": r["heart_killed"],
            }
            yield row, world, change[4]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cards", "route", "combat"])
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--floor", type=int, default=1)
    p.add_argument("--cap", type=int, default=3)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.shard < args.parts or min(args.width, args.cap) < 1:
        p.error("Expected a valid shard and positive cap and width")
    if args.output in (args.source, "train", "test", "student"):
        p.error("Choose a separate output for continuations")
    torch.set_num_threads(1)
    if args.source == "elite":
        pool = [
            r
            for key in ("cards0", "cards1", "late")
            for r in read(ROOT / (key + ".gz"))
            if r["floor"] >= 55
        ]
    else:
        pool = read(ROOT / (args.source + ".gz"))
    parents = [r for r in pool if r["floor"] >= args.floor and not r["heart_killed"]]
    parents.sort(key=lambda r: (-r["floor"], r["index"]))
    parents = parents[args.shard :: args.parts]
    pilot = Pilot(list(range(1, args.width + 1)))
    with gzip.open(ROOT / (args.output + ".gz"), "wt", encoding="utf8") as stream:
        play(pilot, jobs(pilot, parents, args.mode, args.cap, args.offset), stream)


if __name__ == "__main__":
    main()
