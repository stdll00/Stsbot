"""Compare the two first actions of each combat override with identical automatic follow-up."""

import csv
import json
from pathlib import Path

import torch

from scripts.silent_copilot import apply, current
from scripts.silent_copilot_policy import Policy
from stsbot.a20.environment import Runs

ROOT = Path(__file__).resolve().parents[1] / "experiments/silent-copilot"


def finish_turn(policy, log, step, initial):
    """Replay the common prefix and stop as soon as the original turn ends."""
    game = policy.game
    game.env.set_seed_queue(0, [int(log["game_seed"])])
    game.slot = 0
    game.env.reset()
    if int(game.env.episode_seeds()[0]) != int(log["game_seed"]):
        raise RuntimeError("Could not reset to the recorded game")
    for move in log["actions"][:step]:
        if game.step([move])["terminated"][0]:
            raise RuntimeError("Unexpected terminal prefix")
    turn = game.schema.col("scalars", "turn")
    hp = game.schema.col("scalars", "hp")
    original = int(current(game)["scalars"][turn])
    if not original:
        raise ValueError("Expected a combat choice")
    if log.get("heart"):
        past = [p for p in log["heart_plans"] if p["step"] <= step]
        policy.heart.screen = past[-1]["actor_wins"] if past else None
    actions = [initial]
    while True:
        if apply(game, actions[-1]):
            end = game.result(0)
            return end["hp"], end["outcome"], actions
        state = current(game)["scalars"]
        if state[turn] != original:
            return int(state[hp]), "next_turn" if state[turn] else "combat_over", actions
        actions.append(policy.suggest()[0])


def compare(log):
    game = Runs(1, 2026, [int(log["game_seed"])], "silent", ascension=log["ascension"])
    options = {mode: True for mode in ("tactics", "deck", "heart", "shield") if log.get(mode)}
    policy = Policy(game, **options)
    if policy.model_id != log["model_id"]:
        raise ValueError("Expected the same policy as in the recorded games")
    for r in log["reviews"]:
        if not r["turn"] or r["choice"] == r["proposal"]:
            continue
        row = {k: log[k] for k in ("seed", "ascension", "game_seed")}
        row.update({k: r[k] for k in ("step", "floor", "turn", "reason", "suggested", "action")})
        for key in ("proposal", "choice"):
            hp, end, actions = finish_turn(policy, log, r["step"], r[key])
            row[key + "_hp"] = hp
            row[key + "_end"] = end
            row[key + "_actions"] = json.dumps(actions, separators=(",", ":"))
        row["hp_delta"] = row["choice_hp"] - row["proposal_hp"]
        yield row


def main():
    torch.set_num_threads(1)
    rows = []
    for line in (ROOT / "games.jsonl").read_text(encoding="utf8").splitlines():
        log = json.loads(line)
        if not log["automatic_only"]:
            rows.extend(compare(log))
            print(log["seed"], log["ascension"], len(rows), flush=True)
    with (ROOT / "turns.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
