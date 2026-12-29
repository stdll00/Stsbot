"""Run Silent A20H with a frozen battle actor and bounded, paired forecasts."""

import argparse
import gzip
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, train_seed
from sts_env._native import EnvEpisode

from scripts.model_versions import MODELS
from scripts.play_browser import parse_seed
from scripts.silent_ascent import Choices
from scripts.silent_battles import BattleStudent
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.heart import terminal_result
from stsbot.a20.silent_forecast import MAX_CHOICES, Decision, Forecast
from stsbot.a20.student import Student
from stsbot.a20.tactics import boss_swap
from stsbot.cli import positive, seed_value

DATA = Path(__file__).resolve().parents[1] / "experiments" / "silent-forecast"
CONFIG = config_for("silent")
VARIANTS = ("control", "draft", "route", "combined", "forecast")


class Pilot:
    """Use the same model for real games and simulated continuations. No nested search."""

    def __init__(self, batch, variant, *, swap=False):
        if variant not in VARIANTS:
            raise ValueError("Unknown variant")
        self.game = Runs(batch, 2026, character="silent", threads=2)
        self.device = "cpu"
        self.actor = Student.load(MODELS["silent"], "silent").eval()
        self.encode = self.actor.encoder(self.game.schema)
        self.student = BattleStudent(self)
        # Only the non-combat portion of wave7. Do not apply its potion or
        # targeting rules when measuring the effect of the new planner.
        self.rule = Choices(self.game.schema, "wave7", ascension=20)
        self.guard = self.rule.guard
        del self.rule.policies[self.guard.choices["COMBAT_TURN"]]
        values = {}
        if variant in ("draft", "combined", "forecast"):
            values = json.loads((DATA / "draft.json").read_text(encoding="utf8"))["values"]
        self.plan = Forecast(self.game.schema, values)
        self.route = variant in ("route", "combined", "forecast")
        self.battle = variant == "forecast"
        self.swap = swap
        self.neow = self.game.schema.code("decision_kind", "NEOW")

    def moves(self, active, real=None):
        obs = self.game.observe()
        moves = obs["mask"].argmax(1)
        many = active & (obs["mask"].sum(1) > 1)
        self.ranks = {}
        self.edits = {}
        if not many.any():
            return moves
        idx = np.flatnonzero(many)
        actions, scores = self.student.scores({k: v[idx] for k, v in obs.items()})
        # Numerically tied copies of the same move can change order with
        # different batch sizes. Use legal action order to break near ties.
        top = (scores >= scores.max(axis=1, keepdims=True) - 1e-5).argmax(1)
        moves[idx] = actions[np.arange(len(idx)), top]
        if self.battle and real is not None:
            self.ranks = {idx[j]: (actions[j], scores[j]) for j in np.flatnonzero(real[idx])}
        self.guard.correct(obs, active, moves, self.student)
        if self.swap:
            for i in np.flatnonzero(many & (obs["scalars"][:, self.rule.kind] == self.neow)):
                moves[i] = boss_swap(obs, i, moves[i])
        for i in np.flatnonzero(many & self.rule.eligible(obs)):
            view = {k: v[i] for k, v in obs.items()}
            moves[i] = self.rule.choose(view, int(moves[i]))
            if self.plan.values and view["scalars"][self.rule.kind] == self.plan.rewards.reward:
                old = int(moves[i])
                moves[i] = self.plan.draft(obs, i, old)
                if moves[i] != old:
                    self.edits[i] = old
        return moves

    def decision(self, obs, slot, prior, previous):
        ordered = ()
        if slot in self.ranks:
            actions, scores = self.ranks[slot]
            ordered = actions[np.argsort(-scores, kind="stable")]
        return self.plan.decision(
            obs, slot, prior, ordered, previous, route=self.route, battle=self.battle
        )


@dataclass
class Run:
    index: int
    seed: int
    actions: list = field(default_factory=list)
    edits: list = field(default_factory=list)
    forecasts: list = field(default_factory=list)
    previous: tuple | None = None
    offset: int = 0

    def __post_init__(self):
        self.episode = EnvEpisode(CONFIG, self.seed)

    def snapshot(self):
        # The vector engine copies episodes on load. Advance this checkpoint
        # only by actions already taken, never evaluating unobserved outcomes.
        for m in self.actions[self.offset :]:
            if self.episode.step(m):
                raise RuntimeError("Real prefix ended before forecast")
        self.offset = len(self.actions)
        return self.episode

    def finish(self, result):
        if len(self.actions) != result["decisions"]:
            raise RuntimeError("Inconsistent action count")
        return {
            "index": self.index,
            "game_seed": str(self.seed),
            "actions": self.actions,
            "draft": self.edits,
            "forecasts": self.forecasts,
            **result,
        }


class Panel:
    """A suspended real run and a fixed grid of choices × resampled worlds."""

    def __init__(self, run: Run, decision: Decision, trials: int):
        self.run = run
        self.decision = decision
        self.results = np.zeros((len(decision.actions), trials, 3), dtype=np.int32)
        self.trials = trials
        self.first = decision.screen_size(trials)
        self.keep = list(range(len(decision.actions)))
        self.pending = 0
        run.previous = (decision.floor, decision.turn)

    def tasks(self, start=0):
        episode = self.run.snapshot()
        seeds = self.decision.seeds(len(self.run.actions), self.trials)
        stop = self.trials if start else self.first
        self.pending = (stop - start) * len(self.keep)
        for j in range(start, stop):
            sample = episode.copy()
            sample.determinize(seeds[j])
            # load_episode copies this one sampled world for every action.
            for k in self.keep:
                yield sample, self.decision.actions[k], (self, k, j)

    def complete(self, k, j, success, hp, ready):
        self.results[k, j, :2] = success, hp
        self.pending -= 1
        if self.pending:
            return
        d = self.decision
        if j < self.first and self.first < self.trials:
            self.keep = d.survivors(self.results[:, : self.first], self.trials)
            if len(self.keep) > 1:
                ready.extend(self.tasks(self.first))
                return
        pick = self.keep[d.select(self.results[self.keep])] if len(self.keep) > 1 else 0
        full = self.keep if len(self.keep) > 1 else []
        self.run.forecasts.append(
            {
                "step": len(self.run.actions),
                "floor": d.floor,
                "turn": d.turn,
                "choices": list(d.actions),
                "hp_sensitive": d.hp_sensitive,
                "results": [
                    line.tolist() if i in full else line[: self.first].tolist()
                    for i, line in enumerate(self.results)
                ],
                "pick": pick,
            }
        )
        ready.appendleft((self.run.episode, d.actions[pick], self.run))


class Runner:
    """Share slots across independent games, pausing a root while its samples run."""

    def __init__(self, pilot, trials):
        self.pilot = pilot
        self.trials = trials
        self.game = pilot.game
        n = len(self.game.observe()["mask"])
        self.active = np.zeros(n, bool)
        self.real = np.zeros(n, bool)
        self.slots = [None] * n
        self.ready = deque()
        self.events = [
            self.game.schema.col("events", k) for k in ("combat_won", "potions_used", "escaped")
        ]
        self.steps = 0

    def pause(self, obs, moves):
        for i, old in self.pilot.edits.items():
            if self.real[i]:
                run = self.slots[i]
                run.edits.append([len(run.actions), old, int(moves[i])])
        if not (self.pilot.route or self.pilot.battle):
            return
        for i in np.flatnonzero(self.real & (obs["mask"].sum(1) > 1)):
            run = self.slots[i]
            d = self.pilot.decision(obs, i, int(moves[i]), run.previous)
            if d:
                self.ready.extend(Panel(run, d, self.trials).tasks())
                self.active[i] = self.real[i] = False

    def fill(self, starts, moves):
        for i in np.flatnonzero(~self.active):
            if self.ready:
                ep, action, owner = self.ready.popleft()
            else:
                item = next(starts, None)
                if item is None:
                    break
                owner = Run(*item)
                ep = owner.episode
                mask = ep.observation()["mask"][0]
                if mask.sum() != 1:
                    raise RuntimeError("Expected the initial Neow confirmation")
                action = int(mask.argmax())
            self.game.env.load_episode(i, ep)
            self.slots[i] = owner
            self.real[i] = isinstance(owner, Run)
            self.active[i] = True
            moves[i] = action

    def resolve(self, step, done):
        """Stop at room clearance. A failed branch gets no HP from the autoreset slot."""
        simulated = self.active & ~self.real
        if not simulated.any():
            return
        won, used, escaped = step["events"][:, self.events].T
        for i in np.flatnonzero(simulated & (used > 0)):
            panel, k, j = self.slots[i]
            panel.results[k, j, 2] += int(used[i])
        scalars = step["scalars"]
        at_map = scalars[:, self.pilot.rule.kind] == self.pilot.guard.choices["MAP"]
        finished = (won > 0) | (escaped > 0) | at_map
        for i in np.flatnonzero(simulated & (done | finished)):
            panel, k, j = self.slots[i]
            if done[i]:
                stats = self.game.result(i)
                success = stats["heart_killed"]
                hp = stats["hp"] if success else 0
            else:
                success, hp = 1, scalars[i, self.pilot.guard.s["hp"]]
            panel.complete(k, j, success, hp, self.ready)
            self.active[i] = False

    def play(self, starts):
        starts = iter(starts)
        while True:
            obs = self.game.observe()
            moves = self.pilot.moves(self.active, self.real)
            self.pause(obs, moves)
            self.fill(starts, moves)
            if not self.active.any():
                return
            for i in np.flatnonzero(self.real):
                self.slots[i].actions.append(int(moves[i]))
            self.steps += int(self.active.sum())
            step = self.game.step(moves)
            done = step["terminated"].astype(bool)
            self.resolve(step, done)
            for i in np.flatnonzero(self.real & done):
                run = self.slots[i]
                # On a resumed root, the ring's pre-action state still belongs
                # to the previous occupant. Read keys from the checkpoint instead.
                before = obs["scalars"][i]
                if len(run.actions) == run.offset + 1:
                    before = run.episode.observation()["scalars"][0]
                result = terminal_result(self.game, i, before, step)
                yield run.finish(result)
                self.active[i] = self.real[i] = False


@torch.inference_mode()
def play(starts, variant, trials=4, batch=192, *, swap=False):
    width = MAX_CHOICES * trials if variant not in ("control", "draft") else 1
    runner = Runner(Pilot(min(batch, width * len(starts)), variant, swap=swap), trials)
    start = time.monotonic()
    rows = []
    for row in runner.play(starts):
        rows.append(row)
        if len(rows) % 256 == 0:
            print(
                "games",
                len(rows),
                "steps",
                runner.steps,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if len(rows) != len(starts):
        raise RuntimeError("Missing runs")
    return sorted(rows, key=lambda row: row["index"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("--trials", type=int, choices=range(2, 17), default=4)
    p.add_argument("--batch", type=positive, default=192)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=seed_value, default=918460)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--games", type=positive, default=1)
    p.add_argument("--game", type=parse_seed)
    p.add_argument("--train", action="store_true")
    p.add_argument(
        "--swap", action="store_true", help="Always take Neow's boss relic exchange when offered"
    )
    args = p.parse_args()
    if args.start < 0 or (args.game is not None and (args.train or args.start or args.games != 1)):
        p.error("Use --game for a single explicit game, or a non-negative --start for a panel")
    torch.set_num_threads(1)
    if args.game is not None:
        starts = [(0, args.game)]
    else:
        starts = [
            (i, int(train_seed(args.seed, i, 0) if args.train else eval_seed(args.seed, i)))
            for i in range(args.start, args.start + args.games)
        ]
    rows = play(starts, args.variant, args.trials, args.batch, swap=args.swap)
    for r in rows:
        r.update(
            variant=args.variant,
            swap=args.swap,
            trials=args.trials,
            seed=args.seed,
            split="game" if args.game is not None else "train" if args.train else "eval",
        )
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with gzip.open(args.output, "wt", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=out)
    if len(rows) == 1:
        print(json.dumps(rows[0]))
    else:
        print(
            args.variant,
            len(rows),
            {f: sum(r["floor"] >= f for r in rows) for f in [17, 33, 34, 50, 51, 55, 56]},
            "heart kills",
            sum(r["heart_killed"] for r in rows),
        )


if __name__ == "__main__":
    main()
