"""Paired hypothetical futures at a public Act II map fork. No true RNG in planning."""

import gzip
import json

import numpy as np
import torch
from sts_env import train_seed
from sts_env._native import EnvEpisode

from scripts.silent_oracle import CFG, ROOT, Pilot, play, read
from scripts.silent_oracle_search import trace
from stsbot.a20.tactics import CARDS, SOURCE, VERB


def restore(r, t):
    world = EnvEpisode(CFG, int(r["seed"]))
    for action in r["actions"][:t]:
        if world.step(action):
            raise ValueError("Unexpected terminal prefix")
    return world


def forks(pilot, rows):
    s = pilot.guard.s
    for r in rows:
        obs = trace(pilot.game.schema, r)
        for t in np.flatnonzero(
            (obs["scalars"][:, s["decision_kind"]] == pilot.guard.choices["MAP"])
            & (obs["scalars"][:, s["floor"]] >= 17)
            & (obs["scalars"][:, s["floor"]] <= 26)
            & (obs["mask"].sum(1) > 1)
        ):
            prior = r["actions"][t]
            alt = [
                int(m)
                for m in np.flatnonzero(obs["mask"][t])
                if VERB[m] == "CHOOSE_OPTION" and m != prior
            ]
            if not alt or VERB[prior] != "CHOOSE_OPTION":
                continue
            yield r, int(t), int(obs["scalars"][t, s["floor"]]), [prior, alt[0]]
            break


def choose(scores):
    delta = np.asarray(scores)[:, 1] - np.asarray(scores)[:, 0]
    return int(delta.mean() > 0.04 and (delta > 0).sum() >= 3)


def futures(pilot, points):
    game = pilot.game
    s = pilot.guard.s
    n = len(points) * 8
    moves = game.observe()["mask"].argmax(1)
    limit = np.zeros(len(moves), int)
    active = np.arange(len(moves)) < n
    results = np.zeros(len(moves))
    rewards = [None] * n
    for i, (r, t, f, choices) in enumerate(points):
        original = restore(r, t)
        for j in range(4):
            world = original.copy()
            world.determinize(int(train_seed(918316, r["index"], j)))
            for k, m in enumerate(choices):
                slot = 8 * i + 2 * j + k
                game.env.load_episode(slot, world)
                moves[slot] = m
                limit[slot] = f + 5
    reward = game.schema.code("decision_kind", "CARD_REWARD")
    for _ in range(3000):
        ended = game.step(moves)["terminated"].astype(bool)
        active &= ~ended
        obs = game.observe()
        states = obs["scalars"]
        kind = states[:, s["decision_kind"]]
        for i in np.flatnonzero(active & (kind == reward)):
            if rewards[i] is None:
                rewards[i] = [
                    CARDS[obs["cards"][i, SOURCE[m], 0]]
                    for m in np.flatnonzero(obs["mask"][i])
                    if VERB[m] == "SELECT_CARD"
                ]
        stop = active & (kind == pilot.guard.choices["MAP"]) & (states[:, s["floor"]] >= limit)
        for i in np.flatnonzero(stop):
            row = states[i]
            pots = np.count_nonzero(obs["potions"][i, :, pilot.guard.potion_id])
            results[i] = 1 + 0.5 * row[s["hp"]] / max(1, row[s["max_hp"]]) + 0.04 * pots
        active &= ~stop
        if not active.any():
            break
        moves = pilot.moves(active)
    if active.any():
        raise ValueError("Unfinished future")
    for i, (r, t, f, choices) in enumerate(points):
        score = results[i * 8 : i * 8 + 8].reshape(4, 2).tolist()
        yield {
            "index": r["index"],
            "step": t,
            "floor": f,
            "choices": choices,
            "score": score,
            "rewards": rewards[i * 8 : i * 8 + 8],
            "pick": choose(score),
        }


def rerun(rows, plans):
    by_index = {r["index"]: r for r in rows}
    for p in plans:
        if not p["pick"]:
            continue
        r = by_index[p["index"]]
        t = p["step"]
        yield (
            {
                "index": r["index"],
                "seed": r["seed"],
                "actions": r["actions"][:t],
                "changes": [[t, "MAP", p["floor"], *p["choices"]]],
            },
            restore(r, t),
            p["choices"][1],
        )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rows = sorted(read(ROOT / "test.gz"), key=lambda r: r["index"])
    pilot = Pilot(list(range(1, 257)))
    points = list(forks(pilot, rows))
    plans = []
    print("forks", len(points))
    for i in range(0, len(points), 32):
        plans.extend(futures(pilot, points[i : i + 32]))
        print(len(plans), sum(p["pick"] for p in plans))
    (ROOT / "plans.json").write_text(json.dumps(plans), encoding="utf8")
    pilot = Pilot(list(range(1, 1 + max(1, sum(p["pick"] for p in plans)))))
    with gzip.open(ROOT / "public.gz", "wt", encoding="utf8") as f:
        play(pilot, rerun(rows, plans), f)


if __name__ == "__main__":
    main()
