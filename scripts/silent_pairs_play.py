"""Play Silent A20H with a frozen actor and a public, learned take/skip correction."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.play_browser import parse_seed
from scripts.silent_forecast import DEFAULT_BATCH, Pilot, Runner, write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import decision, fork, name
from scripts.silent_pairs_fit import DATA
from scripts.verify_silent_pairs import Replay
from stsbot.a20.silent_pairs import context, gain, group, recommend
from stsbot.cli import positive, seed_value


def fingerprint(policy):
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


class PublicRunner(Runner):
    """Share identical histories. Split only after public policies disagree."""

    def __init__(self, pilot, policies):
        super().__init__(pilot, 4)
        self.policies = policies
        self.changes = defaultdict(list)

    def pause(self, obs, moves):
        # Preserve combined's draft log and its map simulations. No changes in
        # a simulated room, at a different decision kind or after overflow.
        super().pause(obs, moves)
        view = self.pilot.plan.rewards
        reward = obs["scalars"][:, view.s["decision_kind"]] == view.reward
        for i in np.flatnonzero(self.real & reward):
            offer = view.describe(obs, i)
            prior = int(moves[i])
            run = self.slots[i]
            index, modes = run.index
            groups = defaultdict(list)
            for mode in modes:
                policy = self.policies[mode]
                pick = prior if policy is None else recommend(offer, prior, policy)
                groups[pick].append(mode)
                if pick != prior:
                    self.changes[index, mode].append([len(run.actions), prior, pick])
            for j, (pick, members) in enumerate(groups.items()):
                key = index, tuple(members)
                if j == 0:
                    run.index = key
                    moves[i] = pick
                else:
                    task = fork(
                        key, run.seed, run.actions.copy(), run.previous, run.snapshot(), pick
                    )
                    child = task[2]
                    child.edits = run.edits.copy()
                    child.forecasts = run.forecasts.copy()
                    self.ready.append(task)

    @torch.inference_mode()
    def games(self, starts):
        rows = {mode: [] for mode in self.policies}
        for row in self.play(((i, tuple(self.policies)), seed) for i, seed in starts):
            index, modes = row["index"]
            for mode in modes:
                result = dict(row, index=index)
                if self.policies[mode] is not None:
                    result["changes"] = self.changes.pop((index, mode), [])
                rows[mode].append(result)
        for part in rows.values():
            part.sort(key=lambda r: r["index"])
        return rows


def load_policy(data, mode, margin=None):
    policy = json.loads((data / f"{mode}.json").read_text(encoding="utf8"))
    if margin is not None:
        policy["margin"] = margin
    if policy["mode"] != mode or not np.isfinite(policy["margin"]) or policy["margin"] < 0:
        raise ValueError("Invalid draft policy or margin")
    return policy


def explain(row, policy):
    """Describe the corrections after play, using the public offer at each logged step."""
    result = {k: row[k] for k in ("floor", "last_encounter", "heart_killed", "hp")}
    result["changes"] = []
    if row.get("changes"):
        offers = Replay().play(row["game_seed"], row["actions"], row)
        by_step = {offer["step"]: offer for offer in offers}
        for t, old, new in row["changes"]:
            offer = decision(by_step[t], t, old)
            if offer is None or recommend(offer, old, policy) != new or row["actions"][t] != new:
                raise ValueError("Correction does not match the public offer")
            key = context(offer, old, new)
            result["changes"].append(
                {
                    "step": t,
                    "floor": offer["floor"],
                    "prior": name(offer, "prior"),
                    "chosen": name(offer, "other"),
                    "predicted_points": round(gain(key, policy), 3),
                    "comparisons": policy["support"][group(key)],
                }
            )
    return result


def panel(policies, seed, start, games, output):
    """Run from Neow. Never load a baseline trajectory to decide the student's moves."""
    pilot = Pilot(DEFAULT_BATCH, "combined")
    for offset in range(start, start + games, 2048):
        paths = {m: output / m / f"{offset:05d}.jsonl.gz" for m in policies}
        starts = [
            (i, int(eval_seed(seed, i))) for i in range(offset, min(offset + 2048, start + games))
        ]
        block = {}
        if not all(path.exists() for path in paths.values()):
            runner = PublicRunner(pilot, policies)
            block = runner.games(starts)
            print(offset, len(starts), "starts", runner.steps, "simulated steps", flush=True)
        for mode, path in paths.items():
            info = {"split": "eval", "seed": seed, "variant": mode, "trials": 4, "swap": False}
            if policies[mode] is not None:
                info["policy"] = fingerprint(policies[mode])
            rows = block[mode] if block else list(read(path))
            if block:
                for row in rows:
                    row.update(info)
            for row, (i, game) in zip(rows, starts, strict=True):
                if (
                    row["index"] != i
                    or row["game_seed"] != str(game)
                    or any(row[k] != v for k, v in info.items())
                    or row["decisions"] != len(row["actions"])
                ):
                    raise ValueError(f"Unexpected policy or seed in {path}")
            if not path.exists():
                write_rows(path, rows)
            elif block and rows != list(read(path)):
                raise ValueError(f"Partial checkpoint differs: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("single", "paired", "students", "compare"))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--margin", type=float)
    p.add_argument("--game", type=parse_seed)
    p.add_argument("--explain", action="store_true", help="Show only the ending and corrections")
    p.add_argument("--heart", action="store_true", help="Also search combat at the Heart only")
    p.add_argument("--seed", type=seed_value, default=918542)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--games", type=positive, default=1)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    policies = {"combined": None} if args.mode == "compare" else {}
    for mode in ("single", "paired"):
        if args.mode in ("compare", "students", mode):
            policies[mode] = load_policy(args.data, mode, args.margin)
    if args.game is not None:
        if args.start or args.games != 1 or args.output_dir:
            p.error("Use --game separately from panel options")
        runner = PublicRunner(Pilot(12, "heart" if args.heart else "combined"), policies)
        for mode, rows in runner.games([(0, args.game)]).items():
            row = explain(rows[0], policies[mode]) if args.explain else rows[0]
            print(json.dumps(dict(row, variant=mode, search_heart=args.heart)))
    elif args.explain or args.heart:
        p.error("Use --explain and --heart only with --game")
    elif args.start < 0 or not args.output_dir:
        p.error("Specify --game or --output-dir and a nonnegative --start")
    else:
        panel(policies, args.seed, args.start, args.games, args.output_dir)


if __name__ == "__main__":
    main()
