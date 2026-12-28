"""Play Silent A0 or compare policies on training and evaluation seeds."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sts_env import eval_seed, train_seed

from scripts.play_browser import parse_seed
from scripts.silent_credit_eval import ROOT, VERSION, archive, cleared
from stsbot.a20.keys import KeyGuard
from stsbot.a20.tactics import RELICS, SOURCE, VERB
from stsbot.cli import positive, seed_value

PROGRESS_PRESETS = ("wave7", "wave8")
MAP_PRESETS = ("wave6", *PROGRESS_PRESETS)
TARGET_PRESETS = ("wave5", *MAP_PRESETS)
REWARD_PRESETS = ("wave4", *TARGET_PRESETS)
TEMPO_PRESETS = ("wave3", *REWARD_PRESETS)
RESERVE_PRESETS = ("wave", "wave2", *TEMPO_PRESETS)
A0_PRESETS = ("a0", *RESERVE_PRESETS)
OFFER_SCORES = Path(__file__).resolve().parents[1] / "experiments" / "silent-wave" / "offers"


class Relics:
    def __init__(self, schema, values):
        self.values = values
        self.floor = schema.col("scalars", "floor")
        self.overflow = schema.col("scalars", "obs_overflow")

    def choose(self, obs, prior):
        table = self.values.get(str(int(obs["scalars"][self.floor])))
        if not table or VERB[prior] != "CHOOSE_OPTION" or obs["scalars"][self.overflow]:
            return prior
        options = {
            int(a): table.get(RELICS[obs["options"][SOURCE[a], 1]], 0.0)
            for a in np.flatnonzero(obs["mask"])
            if VERB[a] == "CHOOSE_OPTION"
        }
        best = max(options, key=options.get)
        return best if options[best] > options[prior] + 0.04 else prior


class Choices:
    def __init__(self, schema, profile, values=None, *, ascension=0):
        self.kind = schema.col("scalars", "decision_kind")
        self.guard = KeyGuard(schema)
        self.a0 = profile in A0_PRESETS
        self.ascension = ascension
        if self.a0 and ascension and profile not in MAP_PRESETS:
            raise ValueError(f"{profile} is restricted to A0")
        self.reserve = None
        self.policies = {}
        self.clock = profile in TEMPO_PRESETS
        self.combat_floors = (33, 50) if profile in TARGET_PRESETS else (50,)

        def add(policy, *kinds):
            for k in kinds:
                code = schema.code("decision_kind", k)
                if code in self.policies:
                    raise ValueError(f"Overlapping rules for {k}")
                self.policies[code] = policy

        if self.a0:
            from stsbot.a20.silent_a0 import SilentA0Draft
            from stsbot.a20.silent_craft import SilentCraft
            from stsbot.a20.silent_route import SilentRoute

            events = {}
            if profile in RESERVE_PRESETS:
                from stsbot.a20.silent_potions import SilentReserve

                self.reserve = SilentReserve(schema, ascension=ascension)
                events["Ghosts"] = 1
            stock_up = profile == "wave2" or self.clock
            if stock_up:
                events["Masked Bandits"] = 1
                path = OFFER_SCORES / "fork-relic-681284.json"
                scores = json.loads(path.read_text(encoding="utf8"))["values"]
                add(Relics(schema, scores), "BOSS_RELIC")
            if profile in TARGET_PRESETS:
                from stsbot.a20.silent_targets import SilentBossTargets

                add(SilentBossTargets(schema, ascension=ascension), "COMBAT_TURN")
            elif self.clock:
                from stsbot.a20.silent_finisher import TimeWarp

                add(TimeWarp(schema), "COMBAT_TURN")
            rewards = None
            if profile in REWARD_PRESETS:
                path = OFFER_SCORES / "reward-model-681286.json"
                rewards = json.loads(path.read_text(encoding="utf8"))["policy"]
            progress = None
            if profile in PROGRESS_PRESETS:
                objective = "win" if profile == "wave8" else "progress"
                path = OFFER_SCORES / f"{objective}-681289.json"
                progress = json.loads(path.read_text(encoding="utf8"))["policy"]
            learned_map = None
            if profile in MAP_PRESETS:
                from stsbot.a20.silent_map import SilentMap

                path = OFFER_SCORES / "map-model-681288.json"
                learned_map = SilentMap(
                    schema, json.loads(path.read_text(encoding="utf8"))["policy"]
                )
            route = SilentRoute(
                schema,
                event_choices=events,
                early_elites=self.clock,
                learned_map=learned_map,
                ascension=ascension,
            )
            craft = SilentCraft(schema, lean=True, stock_up=stock_up)
            add(route, *route.kinds)
            add(craft, *craft.kinds)
            add(SilentA0Draft(schema, policy=rewards, progress=progress), "CARD_REWARD")
            return

        for name in profile.split("_"):
            if name == "base":
                continue
            if name == "draft":
                from stsbot.a20.silent_draft import SilentDraft

                add(SilentDraft(schema), "CARD_REWARD")
            elif name == "planned":
                from stsbot.a20.silent_plan_draft import PlanDraft

                add(PlanDraft(schema), "CARD_REWARD")
            elif name == "scaling":
                from stsbot.a20.silent_scaling import SilentScaling

                add(SilentScaling(schema), "CARD_REWARD")
            elif name in ("craft", "fitted"):
                from stsbot.a20.silent_craft import SilentCraft

                veto = ()
                if name == "fitted":
                    path = ROOT.parent / "silent-summit" / "early.json"
                    veto = json.loads(path.read_text(encoding="utf8"))["veto"]
                craft = SilentCraft(schema, early_veto=veto)
                add(craft, *craft.kinds)
            elif name == "finisher":
                from stsbot.a20.silent_finisher import SilentFinisher

                add(SilentFinisher(schema), "COMBAT_TURN")
            elif name in ("route", "rest", "key"):
                from stsbot.a20.silent_rest import SilentRest

                add(SilentRest(schema, ruby=name == "rest", safe=name != "key"), "MAP", "CAMPFIRE")
            elif name == "potion":
                from stsbot.a20.silent_potions import SilentPotions

                add(SilentPotions(schema), "COMBAT_TURN")
            elif name == "relic":
                if values is None:
                    raise ValueError("Relic scores required")
                add(Relics(schema, values), "BOSS_RELIC")
            else:
                raise ValueError(name)

    def eligible(self, obs):
        kinds = obs["scalars"][:, self.kind]
        use = np.isin(kinds, list(self.policies))
        if self.clock:
            # Only the selected boss floors need combat observations.
            use &= (kinds != self.guard.choices["COMBAT_TURN"]) | np.isin(
                obs["scalars"][:, self.guard.s["floor"]], self.combat_floors
            )
        return use

    def choose(self, obs, prior):
        if self.a0 and obs["scalars"][self.guard.s["ascension"]] != self.ascension:
            return prior
        policy = self.policies.get(obs["scalars"][self.kind])
        if not policy:
            return prior
        move = policy.choose(obs, prior)
        if not obs["mask"][move]:
            raise ValueError("Illegal move")
        if move != prior and self.guard.restrict(obs, move):
            return prior
        return int(move)


def screen(args, profile):
    import torch

    from scripts.silent_credit_train import Simulator

    n = args.games
    if args.game is not None:
        seeds = [args.game]
    elif args.evaluate:
        seeds = [int(eval_seed(args.seed, i)) for i in range(n)]
    else:
        seeds = [int(train_seed(args.seed, i, 0)) for i in range(n)]
    sim = Simulator(args, seeds, current=True)
    values = (
        json.loads(args.values.read_text(encoding="utf8"))["values"] if "relic" in profile else None
    )
    rule = Choices(sim.game.schema, profile, values)
    learned = None
    if getattr(args, "boss_plan", None):
        from scripts.silent_plans import LivePlans

        if sim.game.schema.code("decision_kind", "COMBAT_TURN") in rule.policies:
            raise ValueError("Use a profile without combat overrides for learned planning")
        learned = LivePlans(sim.game.schema, args.boss_plan, sim.device)
    planners = []
    if getattr(args, "boss_search", None):
        from scripts.model_versions import CITY_VALUE, SILENT_VALUE
        from stsbot.a20.silent_rollout import SilentRollout, time_eater

        if sim.game.schema.code("decision_kind", "COMBAT_TURN") in rule.policies:
            raise ValueError("Use a profile without combat overrides for boss search")
        planners = [
            SilentRollout(sim, floor, CITY_VALUE if floor == 33 else SILENT_VALUE)
            for floor in args.boss_search
        ]
    active = np.ones(n, bool)
    plays = np.zeros((n, 3000), np.int32)
    changes = np.zeros(n, np.int32)
    final_changes = np.zeros(n, np.int32)
    rows = [None] * n
    replacements = [[] for _ in range(n)]
    combat = [[] for _ in range(n)]
    with torch.inference_mode():
        for t in range(plays.shape[1]):
            moves = sim.moves(active)
            if rule.reserve:
                obs = sim.game.observe()
                prior = moves.copy()
                rule.reserve.retry(obs, active, moves, sim.infer)
                sim.guard.correct(obs, active, moves, sim.infer)
                changes += moves != prior
                if args.evaluate:
                    for i in np.flatnonzero(moves != prior):
                        combat[i].append([t, int(prior[i]), int(moves[i])])
            if learned:
                old = int(moves[0])
                moves[0] = learned.choose(sim.game.observe(), old, seeds[0], plays[0, :t])
                changes[0] += int(moves[0] != old)
            for planner in planners:
                prior = moves
                search = active
                if planner.floor == 50 and args.change_limit is not None:
                    search = active & (final_changes < args.change_limit)
                if planner.floor == 50 and args.time_eater:
                    search = search & time_eater(sim.game.schema, sim.game.observe())
                moves = planner.choose(search, prior)
                changes += moves != prior
                if planner.floor == 50:
                    final_changes += moves != prior
            if rule.policies:
                obs = sim.game.observe()
                chosen = rule.eligible(obs)
                for i in np.flatnonzero(chosen & active):
                    old = moves[i]
                    moves[i] = rule.choose({k: v[i] for k, v in obs.items()}, old)
                    changes[i] += int(old != moves[i])
                    if args.evaluate and old != moves[i]:
                        replacements[i].append([t, int(old), int(moves[i])])
            plays[:, t] = moves
            ended = sim.game.step(moves)["terminated"].astype(bool)
            for i in np.flatnonzero(active & ended):
                rows[i] = dict(
                    game_seed=str(seeds[i]),
                    index=int(i),
                    changes=int(changes[i]),
                    actions=plays[i, : t + 1].tolist(),
                    **sim.game.result(i),
                )
                if args.evaluate:
                    rows[i].update(
                        character="silent",
                        variant="fast-" + profile,
                        version=VERSION,
                        seed=args.seed,
                        interventions={"moves": replacements[i]},
                    )
                    if rule.reserve:
                        rows[i]["interventions"]["combat"] = combat[i]
                active[i] = False
            if not active.any():
                break
    if active.any():
        raise ValueError("Unfinished pilot")
    if args.game is not None:
        run = rows[0]
        run.pop("index")
        if learned:
            run["boss_plan"] = learned.log
        if planners:
            run["boss_search"] = [p.floor for p in planners]
            run["final_changes"] = int(final_changes[0])
            run["time_eater_only"] = args.time_eater
        if not args.actions:
            run.pop("actions")
        if rule.a0:
            run["act3_clear"] = cleared(run)
        print(json.dumps({"profile": profile, **run}))
        return
    dest = args.output / f"{profile}-{args.seed}-{n}.jsonl.gz"
    if args.evaluate:
        dest = archive(args.output, "fast-" + profile, 0, args.seed, n)
    dest.write_bytes(
        gzip.compress(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode(), mtime=0
        )
    )
    if rule.a0:
        print(
            json.dumps(
                {
                    "profile": profile,
                    "seed": args.seed,
                    "evaluation": args.evaluate,
                    "act3_clear": sum(map(cleared, rows)),
                    "heart_reached": sum(r["floor"] >= 55 for r in rows),
                    "heart_killed": sum(r["heart_killed"] for r in rows),
                    "games": n,
                    "archive": str(dest),
                }
            ),
            flush=True,
        )
        return
    print(
        profile,
        n,
        [sum(r["floor"] >= f for r in rows) for f in [17, 33, 34, 50]],
        sum(r["act"] == 4 or r["outcome"] == "VICTORY" for r in rows),
        sum(r["heart_killed"] for r in rows),
        sum(r["changes"] for r in rows),
        flush=True,
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profiles",
        nargs="*",
        default=["a0"],
        help="A0 presets (default a0): " + ", ".join(A0_PRESETS),
    )
    parser.add_argument("--seed", type=seed_value, default=681211)
    parser.add_argument("--games", type=positive, default=256)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Use eval_seed for a separate evaluation without search",
    )
    parser.add_argument(
        "--game", type=parse_seed, help="Play one browser-format seed on A0 without saving results"
    )
    parser.add_argument("--actions", action="store_true", help="Print action IDs for --game")
    parser.add_argument(
        "--boss-plan", type=Path, help="Use a fitted Silent boss policy for one --game"
    )
    parser.add_argument(
        "--boss-search",
        action="append",
        type=int,
        choices=(33, 50),
        help="Add two-turn, two-sample boss planning to --game (repeat for both floors)",
    )
    parser.add_argument(
        "--change-limit",
        type=int,
        help="After this many changes on floor 50, hand play back to the student",
    )
    parser.add_argument(
        "--time-eater", action="store_true", help="Restrict floor 50 search to Time Eater"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--values", type=Path, default=ROOT / "relic_scores.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.game is not None:
        if args.evaluate:
            parser.error("Use --evaluate for panels or --game for a single seed")
        args.games = 1
    elif args.actions:
        parser.error("--actions requires --game")
    if args.boss_plan and (args.game is None or args.boss_search):
        parser.error("Use --boss-plan with --game and without --boss-search")
    if args.boss_search and (
        args.game is None or len(set(args.boss_search)) != len(args.boss_search)
    ):
        parser.error("Use --boss-search once per floor with --game")
    if args.change_limit is not None and (
        args.change_limit < 0 or 50 not in (args.boss_search or [])
    ):
        parser.error("Use a nonnegative --change-limit with --boss-search 50")
    if args.time_eater and 50 not in (args.boss_search or []):
        parser.error("Use --time-eater with --boss-search 50")
    if args.output is None:
        root = Path("runs/silent-a0") if set(A0_PRESETS) & set(args.profiles) else ROOT
        args.output = root if args.evaluate else root / "screen"
    torch.set_num_threads(1)
    if args.game is None:
        args.output.mkdir(parents=True, exist_ok=True)
    for profile in args.profiles:
        screen(args, profile)


if __name__ == "__main__":
    main()
