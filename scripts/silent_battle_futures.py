"""Replan the opening action at each major late Silent fight on paired hidden states."""

import argparse
import gzip
import json
from io import StringIO

import numpy as np
import torch
from sts_env import train_seed

from scripts.silent_futures import restore
from scripts.silent_oracle import ROOT, Pilot, play, read
from scripts.silent_oracle_search import trace
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB


def rank(outcomes):
    """Survival first. Use HP only within equal success and potion totals."""
    return tuple(map(sum, zip(*outcomes, strict=True)))


def keep(scores):
    # Always keep the original. The challenger competes again on fresh worlds.
    return [0, max(range(1, len(scores)), key=lambda k: rank(scores[k]))]


def screen(pilot, rows, floor, threat=False):
    s = pilot.guard.s
    for r in rows:
        if r["floor"] < floor:
            continue
        obs = trace(pilot.game.schema, r)
        points = np.flatnonzero(
            (obs["scalars"][:, s["floor"]] == floor)
            & (obs["scalars"][:, s["decision_kind"]] == pilot.guard.choices["COMBAT_TURN"])
            & (obs["mask"].sum(1) > 1)
        )
        if threat:
            raw = obs["scalars"]
            danger = raw[:, s["incoming_max"]] >= raw[:, s["hp"]] + raw[:, s["block"]]
            points = points[danger[points]]
        if not len(points):
            continue
        t = int(points[0])
        current = restore(r, t)
        visible = current.observation()
        if visible["scalars"][0, s["runic_dome"]]:
            continue
        actions, values = pilot.student.scores(visible)
        choices = [r["actions"][t]]
        names = set()
        for m in [choices[0], *actions[0, np.argsort(-values[0])].tolist()]:
            if m < 0:
                continue
            name = (
                (str(VERB[m]), CARDS[visible["cards"][0, SOURCE[m], 0]])
                if VERB[m] == "PLAY"
                else (str(VERB[m]), m)
            )
            if name in names:
                continue
            names.add(name)
            if m != choices[0]:
                choices.append(m)
            if len(choices) == 3:
                break
        if len(choices) < 2:
            continue
        yield {"index": r["index"], "floor": floor, "step": t, "choices": choices}


def rollout(pilot, rows, points, final):
    game = pilot.game
    s = pilot.guard.s
    batch = len(game.observe()["mask"])
    moves = game.observe()["mask"].argmax(1)
    active = np.zeros(batch, bool)
    slots = []
    for p in points:
        world = restore(rows[p["index"]], p["step"])
        picks = keep(p["screen"]) if final else list(range(len(p["choices"])))
        stage = "check" if final else "screen"
        p[stage] = [[] for _ in picks]
        if final:
            p["retained"] = picks
        for j in range(4, 12) if final else range(4):
            alt = world.copy()
            alt.determinize(int(train_seed(918318, p["index"], p["floor"] * 12 + j)))
            for k, choice in enumerate(picks):
                slot = len(slots)
                slots.append((p[stage][k], p["floor"]))
                game.env.load_episode(slot, alt)
                moves[slot] = p["choices"][choice]
                active[slot] = True
    after = {
        game.schema.code("decision_kind", k)
        for k in ("MAP", "COMBAT_REWARD", "CARD_REWARD", "BOSS_RELIC")
    }
    while active.any():
        done = game.step(moves)["terminated"] > 0
        obs = game.observe()
        for i in np.flatnonzero(active):
            target, floor = slots[i]
            row = obs["scalars"][i]
            if done[i]:
                win = game.result(i)["heart_killed"]
                target.append([win, 0, 0])
            elif row[s["floor"]] > floor or row[s["decision_kind"]] in after:
                pots = int(np.count_nonzero(obs["potions"][i, :, pilot.guard.potion_id]))
                relics = {RELICS[k] for k in obs["relics"][i, :, 0] if k}
                hp = 0 if {"Red Skull", "Meat on the Bone"} & relics else int(row[s["hp"]])
                target.append([1, pots, hp])
            else:
                continue
            active[i] = False
        if active.any():
            moves = pilot.moves(active)


def selected(rows, points):
    for p in points:
        a, b = p["check"]
        margin = rank(b)[0] - rank(a)[0]
        p["margin"] = margin
        if margin < 2:
            continue
        r = rows[p["index"]]
        t = p["step"]
        move = p["choices"][p["retained"][1]]
        changes = r.get("changes", []) + [[t, "COMBAT_TURN", p["floor"], r["actions"][t], move]]
        yield (
            {
                "index": r["index"],
                "seed": r["seed"],
                "actions": r["actions"][:t],
                "changes": changes,
            },
            restore(r, t),
            move,
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threat", action="store_true")
    threat = p.parse_args().threat
    torch.set_num_threads(1)
    rows = {r["index"]: r for r in read(ROOT / "test.gz")}
    pilot = Pilot(list(range(1, 161)))
    log = []
    for floor in (33, 50, 51, 55, 56):
        points = list(screen(pilot, rows.values(), floor, threat))
        for i in range(0, len(points), 10):
            chunk = points[i : i + 10]
            rollout(pilot, rows, chunk, False)
            rollout(pilot, rows, chunk, True)
        out = StringIO()
        play(pilot, selected(rows, points), out)
        for r in map(json.loads, out.getvalue().splitlines()):
            rows[r["index"]] = r
        print(floor, len(points), sum(p["margin"] >= 2 for p in points))
        log.extend(points)
    (ROOT / ("threat.json" if threat else "openings.json")).write_text(
        json.dumps(log), encoding="utf8"
    )
    with gzip.open(
        ROOT / ("threat.gz" if threat else "battle.gz"), "wt", encoding="utf8"
    ) as stream:
        for r in rows.values():
            print(json.dumps(r, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
