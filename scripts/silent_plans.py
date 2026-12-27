"""Fit and test one Silent boss decision per fight against the archived A0 student."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, replay_games
from sts_env._native import EnvEpisode

from scripts.silent_ascent import Choices
from scripts.silent_credit_eval import cleared, panel
from scripts.silent_credit_train import Simulator
from scripts.silent_summit_credit import simulate
from stsbot.a20.environment import config_for
from stsbot.a20.silent_plans import ALL_BOSSES, BOSSES, FLOORS, BossPlans, fit, recommend
from stsbot.cli import positive, seed_value

ROOT = Path("experiments/silent-plans")
PROFILE = "rest_draft_craft"


def restore(row, t):
    args = config_for("silent", ascension=0), [int(row["game_seed"])], row["actions"]
    return replay_episodes(*args, [0, len(args[2])], [t], num_threads=1)[0][0]


def points(schema, rows, floor, allowed, trials, *, threat=False):
    """Replay baseline moves only up to the first public trigger in each battle."""
    plan = BossPlans(schema, threat=threat)
    s = plan.s
    for row in rows:
        if row["floor"] < floor:
            continue
        actions = row["actions"]
        obs = schema.alloc_rows(len(actions), tables=("scalars", "mask"))
        result = replay_games(
            config_for("silent", ascension=0),
            [int(row["game_seed"])],
            actions,
            [0, len(actions)],
            None,
            obs,
            num_threads=1,
        )
        if result["status"][0] or not result["terminated"][0] or result["t"][0] != len(actions):
            raise ValueError("Incomplete control")
        state = obs["scalars"]
        ids = np.flatnonzero(state[:, s["floor"]] == floor)
        boss = BOSSES[state[ids[0], s["act_boss_id"]]]
        if boss not in allowed:
            continue
        parent = restore(row, int(ids[0]))
        for step in ids.tolist():
            decision = plan.decision(parent.observation(), actions[step], trials)
            if decision is not None:
                decision.update(index=row["index"], step=step)
                yield parent, decision
                break
            if parent.step(actions[step]):
                break


def alternatives(stream, cases):
    """Share the same simulated hidden state across every legal first action."""
    for parent, case in stream:
        worlds = []
        for seed in case["seeds"]:
            world = parent.copy()
            try:
                world.determinize(seed)
            except ValueError:
                # Some hidden intents under Runic Dome cannot be resampled.
                # In that case never step a copy retaining the actual draw order.
                break
            worlds.append(world)
        if len(worlds) != len(case["seeds"]):
            continue
        for k, world in enumerate(worlds):
            for j, move in enumerate(case["moves"]):
                yield world, move, case["won"][j], k
        cases.append(case)
        if len(cases) % 100 == 0:
            print("decisions", len(cases), flush=True)


class LivePlans:
    """Same policy on a new single game. Only the already-played prefix is available."""

    def __init__(self, schema, path, device):
        from types import SimpleNamespace

        self.info = json.loads(path.read_text(encoding="utf8"))
        self.plan = BossPlans(schema, threat=self.info.get("threat", False))
        self.used = set()
        self.log = []
        self.sim = Simulator(SimpleNamespace(batch=64, seed=2026, device=device))

    def choose(self, obs, prior, seed, prefix):
        trials = self.info["trials"]
        boss = BOSSES[obs["scalars"][0, self.plan.s["act_boss_id"]]]
        if boss not in self.plan.floors or boss in self.used:
            return prior
        minimum = self.info["policy"][boss]["minimum"]
        if minimum > trials:
            return prior
        case = self.plan.decision(obs, prior, trials)
        if case is None:
            return prior
        self.used.add(boss)
        episode = EnvEpisode(config_for("silent", ascension=0), int(seed))
        for move in prefix:
            if episode.step(int(move)):
                raise ValueError("Game ended before planning")
        cases = []
        simulate(self.sim, alternatives([(episode, case)], cases))
        if not cases:
            return prior
        case["action"], case["margin"] = recommend(
            case, minimum, unique=self.info.get("unique", False)
        )
        self.log.append(dict(case, step=len(prefix)))
        return case["action"]


def play_changes(sim, rows, cases):
    """Test chosen moves on the original game and play to the end with the student."""
    output = rows.copy()
    active = np.zeros(len(sim.game.observe()["mask"]), bool)
    choices = Choices(sim.game.schema, PROFILE)
    game = sim.game
    current = [None] * len(active)
    tasks = (c for c in cases if c["prior"] != c["action"])
    while True:
        moves = sim.moves(active)
        obs = game.observe()
        other = np.isin(obs["scalars"][:, choices.kind], list(choices.policies))
        for i in np.flatnonzero(active & other):
            old = int(moves[i])
            moves[i] = choices.choose({k: v[i] for k, v in obs.items()}, old)
            if moves[i] != old:
                row = current[i]
                row["interventions"]["moves"].append([len(row["actions"]), old, int(moves[i])])
        for i in np.flatnonzero(~active):
            case = next(tasks, None)
            if case is None:
                break
            row = rows[case["index"]]
            t, new = case["step"], case["action"]
            game.env.load_episode(i, restore(row, t))
            previous = row["interventions"]
            log = {
                k: [entry for entry in previous.get(k, []) if entry[0] < t]
                for k in ("moves", "combat")
            }
            log["combat"].append([t, case["prior"], new])
            current[i] = dict(row, interventions=log, actions=row["actions"][:t])
            moves[i] = new
            active[i] = True
        if not active.any():
            break
        for i in np.flatnonzero(active):
            current[i]["actions"].append(int(moves[i]))
        done = game.step(moves)["terminated"]
        for i in np.flatnonzero(active & done):
            row = current[i]
            row.update(game.result(i), changes=sum(map(len, row["interventions"].values())))
            output[row["index"]] = row
            active[i] = False
    return output


def dump(path, rows):
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    path.write_bytes(gzip.compress(raw.encode(), mtime=0))


def evaluate(sim, source, floor, args, policy):
    floors = ALL_BOSSES if args.threat else FLOORS
    minimum = {b: policy[b]["minimum"] if policy else 1 for b, f in floors.items() if f == floor}
    allowed = {b for b, n in minimum.items() if n <= args.trials}
    cases = []
    if allowed:
        stream = points(sim.game.schema, source, floor, allowed, args.trials, threat=args.threat)
        simulate(sim, alternatives(stream, cases))
    for case in cases:
        case["action"], case["margin"] = recommend(case, minimum[case["boss"]], unique=args.unique)
    print(
        floor,
        len(cases),
        "simulated",
        sum(len(c["moves"]) * args.trials for c in cases),
        flush=True,
    )
    output = play_changes(sim, source, cases)
    for case in cases:
        i = case["index"]

        def win(row):
            return row["act"] >= 3 if floor == 33 else cleared(row)

        case.update(
            before=int(win(source[i])),
            after=int(win(output[i])),
            delta=int(win(output[i])) - int(win(source[i])),
            clear_delta=int(cleared(output[i])) - int(cleared(source[i])),
        )
    for boss in minimum:
        subset = [c for c in cases if c["boss"] == boss]
        print(
            boss,
            len(subset),
            "changes",
            sum(c["action"] != c["prior"] for c in subset),
            "gain",
            sum(c["delta"] == 1 for c in subset),
            "loss",
            sum(c["delta"] == -1 for c in subset),
            "Act III net",
            sum(c["clear_delta"] for c in subset),
            flush=True,
        )
    return output, cases


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("fit", "test"))
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--source", type=Path, default=Path("experiments/silent-summit"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--games", type=positive, default=1024)
    parser.add_argument("--batch", type=positive, default=256)
    parser.add_argument("--trials", type=positive, default=3)
    parser.add_argument(
        "--unique",
        action="store_true",
        help="Test the same thresholds but keep the student if the best simulation score is tied",
    )
    parser.add_argument(
        "--threat",
        action="store_true",
        help="Wait for a potentially lethal hit in any Act II or III boss fight",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.unique and (args.task != "test" or args.threat):
        parser.error("Use --unique only to evaluate the fitted early policy")
    if args.threat:
        args.output = args.output / "threat"
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    trained = args.output / "policy.json"
    policy = None
    if args.task == "test":
        info = json.loads(trained.read_text(encoding="utf8"))
        if (
            args.seed == info["seed"]
            or args.trials != info["trials"]
            or args.threat != info.get("threat", False)
        ):
            parser.error("Need a separate test seed and the fitted trial budget")
        policy = info["policy"]
        if args.unique:
            args.output = args.output / "unique"
            args.output.mkdir(exist_ok=True)
            info["unique"] = True
            (args.output / "policy.json").write_text(
                json.dumps(info, indent=2) + "\n", encoding="utf8"
            )
    base = panel(args.source, "fast-" + PROFILE, 0, args.seed, args.games, None)
    sim = Simulator(args)
    data = []
    current = base
    for floor in (33, 50):
        # Fit both bosses from untreated controls. At test time the second fight
        # must use the actual earlier decisions made by the frozen policy.
        current, cases = evaluate(sim, base if policy is None else current, floor, args, policy)
        data.extend(cases)
        dump(args.output / f"decisions-{args.seed}.jsonl.gz", data)
    if policy is None:
        result = {
            "seed": args.seed,
            "games": len(base),
            "trials": args.trials,
            "policy": fit(data, args.trials, threat=args.threat),
        }
        if args.threat:
            result["threat"] = True
        trained.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        for row in current:
            row["variant"] = "fast-plans-unique" if args.unique else "fast-plans"
        name = "unique-plans" if args.unique else "plans"
        dump(args.output / f"{name}-{args.seed}.jsonl.gz", current)
        print("clears", sum(map(cleared, base)), sum(map(cleared, current)), flush=True)


if __name__ == "__main__":
    main()
