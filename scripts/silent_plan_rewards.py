"""Compare all takes and skip at the first reward changed by the boss-aware draft."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, replay_episodes, replay_games

from scripts.silent_ascent import Choices
from scripts.silent_credit_eval import panel
from scripts.silent_credit_fit import targets
from scripts.silent_credit_train import Simulator, siblings, simulate
from stsbot.a20.environment import config_for
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_draft import draft
from stsbot.a20.silent_plan_draft import planned
from stsbot.cli import positive, seed_value


class Continuation(Simulator):
    """Only the fork action changes. Use rest_draft_craft on every continuation."""

    def __init__(self, args):
        super().__init__(args)
        self.rule = Choices(self.game.schema, "rest_draft_craft")

    def moves(self, active):
        moves = super().moves(active)
        obs = self.game.observe()
        kinds = np.isin(obs["scalars"][:, self.rule.kind], list(self.rule.policies))
        for i in np.flatnonzero(active & kinds):
            moves[i] = self.rule.choose({k: v[i] for k, v in obs.items()}, moves[i])
        return moves


def forks(args, schema, rows):
    view = RewardView(schema)
    cfg = config_for("silent", ascension=0)
    count = 0
    for source in rows:
        actions = source["actions"]
        index, n = source["index"], len(actions)
        run = (cfg, [int(source["game_seed"])], actions, [0, n])
        obs = schema.alloc_rows(n, tables=("scalars", "mask", "cards", "relics"))
        out = replay_games(*run, None, obs, num_threads=1)
        if out["status"][0] or out["t"][0] != n or not out["terminated"][0]:
            raise ValueError("Invalid control run")
        original = {t: a for t, a, _ in source["interventions"]["moves"]}
        points = np.flatnonzero(obs["scalars"][:, view.s["decision_kind"]] == view.reward)
        for step in points.tolist():
            offer = view.describe(obs, step)
            if not offer:
                continue
            prior = actions[step]
            raw = original.get(step, prior)
            if draft(offer, raw) != prior:
                raise ValueError("Baseline does not match recorded reward")
            chosen = planned(offer, raw)
            if chosen == prior:
                continue
            parent = replay_episodes(*run, [step], num_threads=1)[0][0]
            if parent is None or view.describe(parent.observation(), 0) != offer:
                raise ValueError("Could not restore the same offer")
            offer.update(parent=index, step=step, prior=prior, chosen=chosen, worlds=[])
            seeds = [eval_seed(args.seed, index * args.repeats + k) for k in range(args.repeats)]
            yield from siblings(parent, offer, seeds)
            count += 1
            if count == args.offers:
                return
            break


def summarize(rows):
    """Sum conditional win probabilities, counting each parent only once."""
    if not rows or len({r["parent"] for r in rows}) != len(rows):
        raise ValueError("Expected one changed offer per affected run")
    scores = {name: np.zeros(3) for name in ("prior", "chosen", "skip")}
    for row in rows:
        # Act II boss survival means reaching Act III. For Act III use Act IV entry.
        values = targets(row)[:, [0 if row["act"] == 2 else 2, 2, 3]]
        scores["skip"] += values[row["names"].index("")]
        for key in ("prior", "chosen"):
            scores[key] += values[row["choices"].index(row[key])]
    return {
        "offers": len(rows),
        "branches": sum(len(r["worlds"]) * len(r["choices"]) for r in rows),
        "rates": {
            key: dict(zip(("next_boss", "act3_clear", "heart_killed"), (s / len(rows)).tolist()))
            for key, s in scores.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", type=Path, default=Path("experiments/silent-summit"))
    parser.add_argument("--panel-seed", type=seed_value, default=681235)
    parser.add_argument("--games", type=positive, default=1024)
    parser.add_argument("--seed", type=seed_value, default=721991)
    parser.add_argument("--offers", type=positive, default=48)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--batch", type=positive, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("experiments/silent-plans/reward"))
    args = parser.parse_args()
    if args.seed == args.panel_seed:
        parser.error("Use separate seeds for the original runs and reward continuations")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = panel(args.parents, "fast-rest_draft_craft", 0, args.panel_seed, args.games, None)
    sim = Continuation(args)
    path = args.output / "branches.jsonl.gz"
    simulate(sim, forks(args, sim.game.schema, rows), path)
    with gzip.open(path, "rt", encoding="utf8") as f:
        stats = summarize(list(map(json.loads, f)))
    stats.update(panel_seed=args.panel_seed, seed=args.seed, repeats=args.repeats)
    report = json.dumps(stats, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
