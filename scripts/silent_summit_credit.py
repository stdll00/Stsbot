"""Attribute Silent Act III wins to successive changes from the baseline at floor 50."""

import argparse
import gzip
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, replay_episodes, train_seed, vocab_names

from scripts.silent_credit_eval import cleared
from scripts.silent_credit_train import Simulator
from scripts.silent_summit import read
from stsbot.a20.compare import mcnemar
from stsbot.a20.environment import config_for
from stsbot.a20.tactics import CARDS, SOURCE, VERB
from stsbot.cli import positive, seed_value

POTIONS = ("", *vocab_names()["potion"])
CAPS = (0, 1, 2, 4, 8, 16, 32, None)


def describe(obs, action):
    verb = str(VERB[action])
    if verb == "PLAY":
        return CARDS[obs["cards"][0, SOURCE[action], 0]]
    if verb == "USE_POTION":
        return "potion/" + POTIONS[obs["potions"][0, SOURCE[action], 0]]
    return verb


def continuations(schema, before, after, cases):
    """The j-th control takes the first j overrides, then plays the student to the end.

    Only intermediate histories need simulation. The zero and full budgets are
    the paired archives themselves. Never use the realized outcome for planning.
    """
    cfg = config_for("silent", ascension=0)
    s = {c.name: c.offset for c in schema["scalars"].columns}
    combat = schema.code("decision_kind", "COMBAT_TURN")
    for source, row in zip(before, after, strict=True):
        if source["game_seed"] != row["game_seed"]:
            raise ValueError("Unpaired seeds")
        actions = row["actions"]
        start = row.get("fork", len(actions))
        log = [v for v in row.get("interventions", {}).get("combat", []) if v[0] >= start]
        if not log:
            if cleared(source) != cleared(row):
                raise ValueError("Unexplained change in outcome")
            continue
        t, old, _ = log[0]
        if source["actions"][: t + 1] != [*actions[:t], old]:
            raise ValueError("The first intervention must diverge from the paired control")
        episode = replay_episodes(
            cfg, [int(row["game_seed"])], actions, [0, len(actions)], [t], num_threads=1
        )[0][0]
        record = {
            "index": row["index"],
            "steps": [],
            "wins": [int(cleared(source))] + [None] * (len(log) - 1) + [int(cleared(row))],
        }
        cases.append(record)
        pos = t
        for j, (t, old, new) in enumerate(log):
            if (j and t <= pos) or not 0 <= t < len(actions):
                raise ValueError("Invalid combat step")
            for move in actions[pos:t]:
                if episode.step(move):
                    raise ValueError("Past final action")
            obs = episode.observation()
            state = obs["scalars"][0]
            if (
                actions[t] != new
                or old == new
                or not 0 <= old < obs["mask"].shape[1]
                or not obs["mask"][0, old]
                or state[s["floor"]] != 50
                or state[s["decision_kind"]] != combat
            ):
                raise ValueError("Expected a legal combat substitution at floor 50")
            record["steps"].append(
                [t, int(state[s["turn"]]), describe(obs, old), describe(obs, new)]
            )
            if j:
                yield episode, old, record["wins"], j
            pos = t


@torch.inference_mode()
def attribute(args, before, after):
    sim = Simulator(args)
    cases = []
    pending = continuations(sim.game.schema, before, after, cases)
    simulate(sim, pending)
    return cases


def simulate(sim, pending, *, rule=None, outcome=None):
    """Evaluate the intermediate prefixes with a common continuation policy."""
    game = sim.game
    active = np.zeros(len(game.observe()["mask"]), bool)
    jobs = [None] * len(active)
    # At A0 there is exactly one Act III boss. Its defeat fixes our endpoint.
    won = game.schema.col("events", "boss_won")
    while True:
        moves = sim.moves(active)
        if rule is not None:
            obs = game.observe()
            kinds = np.isin(obs["scalars"][:, rule.kind], list(rule.policies))
            for i in np.flatnonzero(active & kinds):
                moves[i] = rule.choose({k: v[i] for k, v in obs.items()}, moves[i])
        for i in np.flatnonzero(~active):
            task = next(pending, None)
            if task is None:
                break
            episode, old, wins, j = task
            game.env.load_episode(i, episode)
            moves[i] = old
            jobs[i] = wins, j
            active[i] = True
        if not active.any():
            break
        out = game.step(moves)
        victory = (out["events"][:, won] > 0) & (outcome is None)
        for i in np.flatnonzero(active & (victory | out["terminated"].astype(bool))):
            wins, j = jobs[i]
            if outcome is None:
                wins[j] = int(victory[i] or cleared(game.result(i)))
            else:
                wins[j] = outcome(game.result(i))
            active[i] = False


def summarize(cases):
    stats = {}
    for item in cases:
        for (_, _, _, move), (a, b) in zip(item["steps"], pairwise(item["wins"]), strict=True):
            key = "USE_POTION" if move.startswith("potion/") else move
            entry = stats.setdefault(key, {"changes": 0, "gain": 0, "loss": 0})
            entry["changes"] += 1
            entry["gain"] += int(b > a)
            entry["loss"] += int(b < a)
    return stats


def score(cases, cap):
    """Count only one paired outcome per run, even if many steps changed it."""
    gain = loss = changes = 0
    for case in cases:
        wins = case["wins"]
        j = len(wins) - 1 if cap is None else min(len(wins) - 1, cap)
        gain += int(wins[j] > wins[0])
        loss += int(wins[j] < wins[0])
        changes += j
    return {"cap": cap, "changes": changes, "gain": gain, "loss": loss, "p": mcnemar(gain, loss)}


def fit(cases):
    """On training seeds only, learn when to hand play back to the student."""
    grid = [score(cases, cap) for cap in CAPS]
    # Prefer fewer interventions if the number of wins is tied.
    best = max(grid, key=lambda x: x["gain"] - x["loss"])
    return {"cap": best["cap"], "grid": grid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("dest", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", type=seed_value, help="Fit a change limit on this train_seed panel")
    mode.add_argument(
        "--eval", type=seed_value, help="Evaluate a frozen limit on this eval_seed panel"
    )
    parser.add_argument(
        "--policy", type=Path, required=True, help="JSON limit to write (--fit) or read (--eval)"
    )
    parser.add_argument("--batch", type=positive, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len({p.resolve() for p in (args.source, args.candidate, args.dest, args.policy)}) < 4:
        parser.error("Choose a separate attribution archive")
    args.seed = 2026
    torch.set_num_threads(1)
    before, after = read(args.source), read(args.candidate)
    for i, row in enumerate(before):
        seed = train_seed(args.fit, i, 0) if args.fit is not None else eval_seed(args.eval, i)
        if int(row["game_seed"]) != seed:
            raise ValueError("Unexpected panel or seed")
    if args.eval is not None:
        cap = json.loads(args.policy.read_text(encoding="utf8"))["cap"]
        if cap is not None and (type(cap) is not int or cap not in CAPS):
            raise ValueError("Unsupported change limit")
    cases = attribute(args, before, after)
    totals = summarize(cases)
    if sum(r["gain"] - r["loss"] for r in totals.values()) != sum(map(cleared, after)) - sum(
        map(cleared, before)
    ):
        raise ValueError("Attribution does not reconcile with outcomes")
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    if args.fit is not None:
        policy = {"train_seed": args.fit, "games": len(before), **fit(cases)}
        args.policy.parent.mkdir(parents=True, exist_ok=True)
        args.policy.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf8")
        cap = policy["cap"]
    data = {"by_move": totals, "cases": cases, "learned": score(cases, cap)}
    args.dest.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(len(cases), "fights", sum(r["changes"] for r in totals.values()), "substitutions")
    print(data["learned"])


if __name__ == "__main__":
    main()
