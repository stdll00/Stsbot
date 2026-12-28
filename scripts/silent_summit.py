"""Replay the prefix and compare Silent boss decisions in synchronized batches."""

import argparse
import gzip
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sts_env import replay_episodes, replay_games

from scripts.model_versions import CITY_VALUE, SILENT_VALUE
from scripts.silent_ascent import Choices
from scripts.silent_credit_eval import cleared
from scripts.silent_credit_train import Simulator
from stsbot.a20.environment import config_for
from stsbot.a20.silent_rollout import SilentRollout, time_eater
from stsbot.cli import positive


def read(path):
    with gzip.open(path, "rt") as data:
        rows = list(map(json.loads, data))
    if (
        not rows
        or len({r["game_seed"] for r in rows}) != len(rows)
        or any(
            r["index"] != i
            or r["ascension"]
            or r["illegal_actions"]
            or r["start_floor"]
            or len(r["actions"]) != r["decisions"]
            for i, r in enumerate(rows)
        )
    ):
        raise ValueError("Expected complete A0 runs")
    return rows


def starts(game, rows, floor):
    """Restore public observations and the exact hidden state in the real game only."""
    column = game.schema.col("scalars", "floor")
    stops = []
    for first in range(0, len(rows), 32):
        group = rows[first : first + 32]
        offsets = np.cumsum([0] + [len(r["actions"]) for r in group])
        args = (
            config_for("silent", ascension=0),
            [int(r["game_seed"]) for r in group],
            [a for r in group for a in r["actions"]],
            offsets,
        )
        obs = game.schema.alloc_rows(int(offsets[-1]), tables=("scalars", "mask"))
        result = replay_games(*args, None, obs, num_threads=3)
        if (
            result["status"].any()
            or result["truncated"].any()
            or not result["terminated"].all()
            or not np.array_equal(result["t"], np.diff(offsets))
        ):
            raise ValueError("Bad control run")
        levels = obs["scalars"][:, column]
        points = []
        for lo, hi in itertools.pairwise(offsets):
            at = np.flatnonzero(levels[lo:hi] == floor)
            if not len(at):
                raise ValueError("Missing boss")
            points.append(int(at[0]))
        episodes, _ = replay_episodes(*args, points, num_threads=3)
        for i, episode in enumerate(episodes, first):
            if episode is None:
                raise ValueError("Cannot restore entrance")
            game.env.load_episode(i, episode)
            for k, v in episode.observation().items():
                game.observe()[k][i] = v[0]
        stops.extend(points)
    return stops


@torch.inference_mode()
def branch(rows, profile, floor, plan, trials, turns, device, *, time_only=False):
    sim = Simulator(SimpleNamespace(batch=len(rows), seed=2026, device=device))
    game = sim.game
    rule = Choices(game.schema, profile)
    if game.schema.code("decision_kind", "COMBAT_TURN") in rule.policies:
        raise ValueError("Use a profile without combat overrides for a paired branch")
    col = game.schema.col("scalars", "floor")
    stops = starts(game, rows, floor)
    actions = [r["actions"][:t] for r, t in zip(rows, stops, strict=True)]
    logs = []
    for row, t in zip(rows, stops, strict=True):
        source = row.get("interventions", {})
        logs.append({k: [v for v in source.get(k, []) if v[0] < t] for k in ("moves", "combat")})
    if plan in ("rollout", "turns"):
        simulator = sim
        if plan == "turns":
            from scripts.silent_battles import BattleStudent

            simulator = SimpleNamespace(game=game, device=device, infer=BattleStudent(sim, floor))
            planned = np.full(len(rows), -1)
            turn = game.schema.col("scalars", "turn")
        search = SilentRollout(
            simulator, floor, CITY_VALUE if floor == 33 else SILENT_VALUE, trials, turns
        )
    elif plan == "finisher":
        from stsbot.a20.silent_finisher import SilentFinisher

        finisher = SilentFinisher(game.schema)
    elif plan != "none":
        raise ValueError("Unknown plan")
    live = np.ones(len(rows), bool)
    output = [None] * len(rows)
    if time_only:
        if floor != 50:
            raise ValueError("Time Eater can only be selected on floor 50")
        live = time_eater(game.schema, game.observe())
        for i in np.flatnonzero(~live):
            output[i] = {**rows[i], "fork": stops[i]}
        if not live.any():
            return output
    for tick in range(3000):
        obs = game.observe()
        level = obs["scalars"][:, col]
        prior = sim.moves(live)
        moves = prior.copy()
        if plan == "rollout":
            moves = search.choose(live, prior)
        elif plan == "turns":
            # Reconsider the plan at most once per turn, after the player has
            # seen the next hand. Never reuse an imagined draw as a real one.
            current = obs["scalars"][:, turn]
            active = (
                live
                & (level == floor)
                & (obs["scalars"][:, rule.kind] == search.combat)
                & (planned != current)
                & (obs["mask"].sum(1) > 1)
            )
            planned[active] = current[active]
            moves = search.choose(active, prior)
        elif plan == "finisher":
            for i in np.flatnonzero(live & (level == floor)):
                moves[i] = finisher.choose({k: v[i] for k, v in obs.items()}, prior[i])
        # A floor 33 fork can still encounter ordinary Act III fights. Keep
        # the same potion policy in both arms after leaving the boss room.
        if rule.reserve:
            moves = moves.copy()
            rule.reserve.retry(obs, live, moves, sim.infer)
            sim.guard.correct(obs, live, moves, sim.infer)
        for i in np.flatnonzero(live & (prior != moves)):
            logs[i]["combat"].append([len(actions[i]), int(prior[i]), int(moves[i])])
        for i in np.flatnonzero(live & np.isin(obs["scalars"][:, rule.kind], list(rule.policies))):
            old = moves[i]
            moves[i] = rule.choose({k: v[i] for k, v in obs.items()}, old)
            if old != moves[i]:
                logs[i]["moves"].append([len(actions[i]), int(old), int(moves[i])])
        for i in np.flatnonzero(live):
            actions[i].append(int(moves[i]))
        ended = game.step(moves)["terminated"].astype(bool)
        for i in np.flatnonzero(live & ended):
            output[i] = {
                **rows[i],
                **game.result(i),
                "actions": actions[i],
                "interventions": logs[i],
                "fork": stops[i],
                "changes": len(logs[i]["moves"]) + len(logs[i]["combat"]),
            }
            for key in ("heart_start_hp", "heart_start_potions"):
                output[i].pop(key, None)
            live[i] = False
        if not live.any():
            break
        if tick % 10 == 0:
            print(
                "step",
                tick,
                "active",
                live.sum(),
                "on boss",
                sum(live & (level == floor)),
                flush=True,
            )
    if live.any():
        raise RuntimeError("Incomplete branch")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--floor", type=int, choices=(33, 50), default=50)
    parser.add_argument(
        "--plan",
        choices=("rollout", "turns", "finisher", "none"),
        default="rollout",
        help="rollout searches every choice, turns searches once per turn",
    )
    parser.add_argument("--profile", default="rest_draft")
    parser.add_argument(
        "--time-eater", action="store_true", help="Only branch against Time Eater on floor 50"
    )
    parser.add_argument("--trials", type=positive, default=2)
    parser.add_argument("--turns", type=positive, default=2)
    parser.add_argument("--batch", type=positive, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.plan == "finisher" or args.time_eater) and args.floor != 50:
        parser.error("This option targets Act III bosses only")
    torch.set_num_threads(1)
    base = read(args.source)
    if args.dest.resolve() == args.source.resolve():
        parser.error("Choose a different file for the intervention")
    entrants = [r for r in base if r["floor"] >= args.floor]
    out = base.copy()
    for start in range(0, len(entrants), args.batch):
        batch = entrants[start : start + args.batch]
        for r in branch(
            batch,
            args.profile,
            args.floor,
            args.plan,
            args.trials,
            args.turns,
            args.device,
            time_only=args.time_eater,
        ):
            out[r["index"]] = r
    for row in out:
        row["variant"] = args.dest.name.split(".")[0]
    print(
        "fights",
        len(entrants),
        "old",
        sum(map(cleared, base)),
        "new",
        sum(map(cleared, out)),
        "hearts",
        sum(r["heart_killed"] for r in out),
        flush=True,
    )
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    temp = args.dest.with_suffix(".tmp")
    temp.write_bytes(
        gzip.compress(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in out).encode(), mtime=0
        )
    )
    temp.replace(args.dest)


if __name__ == "__main__":
    main()
