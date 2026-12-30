"""Run Silent A20H with a frozen battle actor and bounded, paired forecasts."""

import argparse
import gzip
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sts_env import eval_seed, train_seed
from sts_env._native import EnvEpisode

from scripts.model_versions import MODELS
from scripts.play_browser import parse_seed
from scripts.silent_ascent import Choices
from scripts.silent_battles import BattleStudent
from stsbot.a20 import silent_rewards
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.heart import terminal_result
from stsbot.a20.heart_value import PRIOR, LearnedBeam, Search, ValueModel
from stsbot.a20.review import restore
from stsbot.a20.silent_forecast import BOSS_FLOORS, MAX_CHOICES, Decision, DoubleBoss, Forecast
from stsbot.a20.student import Student
from stsbot.a20.tactics import boss_swap
from stsbot.cli import positive, seed_value

DATA = Path(__file__).resolve().parents[1] / "experiments" / "silent-forecast"
CONFIG = config_for("silent")
DEFAULT_BATCH = 192
HEART = ("heart", "beam")
PLANNERS = ("combined", "forecast", *HEART, *BOSS_FLOORS, *silent_rewards.MODES)
VARIANTS = ("control", "draft", "route", *PLANNERS)
DRAFT = ("draft", *PLANNERS)
ROUTE = ("route", *PLANNERS)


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
        if variant in DRAFT:
            values = json.loads((DATA / "draft.json").read_text(encoding="utf8"))["values"]
        self.plan = Forecast(self.game.schema, values)
        self.route = variant in ROUTE
        self.battle = variant == "forecast"
        self.boss_mode = variant if variant in BOSS_FLOORS else None
        self.reward_mode = variant if variant in silent_rewards.MODES else None
        self.heart = None
        self.always_deep = variant == "beam"
        if variant in HEART:
            # The multi-turn search needs one independent slot. Other battles
            # stay on the same actor as combined, including simulated rooms.
            self.heart = LearnedBeam(
                Runs(1, 2026, character="silent"), ValueModel("silent", PRIOR, Search())
            )
        self.swap = swap
        self.neow = self.game.schema.code("decision_kind", "NEOW")

    def rank(self, obs):
        actions, scores = self.student.scores(obs)
        # Near ties between copies can change order with the batch size.
        top = (scores >= scores.max(axis=1, keepdims=True) - 1e-5).argmax(1)
        return actions[np.arange(len(actions)), top], actions, scores

    def moves(self, active, real=None):
        obs = self.game.observe()
        moves = obs["mask"].argmax(1)
        many = active & (obs["mask"].sum(1) > 1)
        self.ranks = {}
        self.edits = {}
        if not many.any():
            return moves
        idx = np.flatnonzero(many)
        moves[idx], actions, scores = self.rank({k: v[idx] for k, v in obs.items()})
        if (self.battle or self.boss_mode) and real is not None:
            needed = real[idx]
            if self.boss_mode:
                floors = obs["scalars"][idx, self.guard.s["floor"]]
                needed &= np.isin(floors, BOSS_FLOORS[self.boss_mode])
            self.ranks = {idx[j]: (actions[j], scores[j]) for j in np.flatnonzero(needed)}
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
            obs,
            slot,
            prior,
            ordered,
            previous,
            route=self.route,
            battle=self.battle,
            boss_mode=self.boss_mode,
        )

    def heart_screen(self, step, prior, trials):
        """Play the frozen actor on sampled Heart draws before paying for a beam."""
        game = self.heart.game
        env = game.env
        turn = int(game.observe()["scalars"][0, self.guard.s["turn"]])
        seeds = Decision(56, turn, (prior,), False).seeds(step, trials)
        wins = 0
        try:
            # This API resamples hidden intents under Runic Dome. If it cannot
            # draw a fair sample, leave this turn with the actor.
            slots, failed = env.pool_roots([0] * trials, seeds, strict=False)
            if len(failed):
                return None
            moves = np.full(trials, prior, dtype=np.int32)
            while len(slots):
                out = env.alloc_pool_block(len(slots))
                env.pool_step(slots, moves, out)
                if out["error_code"].any() or out["truncated"].any():
                    raise RuntimeError("Invalid sampled Heart continuation")
                won = out["events"][:, self.heart.clear] > 0
                wins += int(won.sum())
                live = ~won & (out["terminated"] == 0)
                slots = slots[live]
                if len(slots):
                    obs = {k: out[k][live] for k in game.schema.obs_tables}
                    moves, _, _ = self.rank(obs)
            return wins
        finally:
            env.pool_clear()

    def heart_move(self, run, turn, prior, trials):
        """Screen once per turn. The beam ablation bypasses the screen."""
        first = not run.heart_search or run.heart_search[-1]["turn"] != turn
        if not self.always_deep and not first and run.heart_search[-1]["wins"] != 0:
            return prior
        restore(self.heart.game, run.snapshot())
        if first:
            step = len(run.actions)
            wins = None if self.always_deep else self.heart_screen(step, prior, trials)
            run.heart_search.append({"step": step, "turn": turn, "wins": wins, "nodes": 0})
            if not self.always_deep and wins != 0:
                return prior
        before = self.heart.nodes
        action = self.heart.choose()
        run.heart_search[-1]["nodes"] += self.heart.nodes - before
        return prior if action is None else action


@dataclass
class Run:
    index: int
    seed: int
    actions: list = field(default_factory=list)
    edits: list = field(default_factory=list)
    forecasts: list = field(default_factory=list)
    previous: tuple | None = None
    offset: int = 0
    heart_search: list = field(default_factory=list)
    rewards: list = field(default_factory=list)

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
            **({"heart_search": self.heart_search} if self.heart_search else {}),
            **({"rewards": self.rewards} if self.rewards else {}),
            **result,
        }


class Panel:
    """A suspended real run and a fixed grid of choices × resampled worlds."""

    def __init__(self, run: Run, decision: Decision, trials: int):
        self.run = run
        self.decision = decision
        self.results = np.zeros((len(decision.actions), trials, decision.columns), dtype=np.int32)
        self.trials = trials
        self.first = decision.screen_size(trials)
        self.keep = [0] if decision.guarded else list(range(len(decision.actions)))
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
        # Screen the actor first. Only pay for alternatives when it has
        # no sampled win. Reuse exactly the same seeds for their first round.
        if d.guarded and k == 0 and j < self.first:
            if self.results[0, : self.first, 0].any():
                self.record(0, [self.first] + [0] * (len(d.actions) - 1), ready)
                return
            self.keep = list(range(1, len(d.actions)))
            ready.extend(self.tasks())
            return
        if j < self.first:
            self.keep = d.survivors(self.results[:, : self.first], self.trials)
            if self.first < self.trials and len(self.keep) > 1:
                ready.extend(self.tasks(self.first))
                return
        pick = self.keep[d.select(self.results[self.keep])] if len(self.keep) > 1 else 0
        counts = [self.first] * len(d.actions)
        if len(self.keep) > 1:
            for i in self.keep:
                counts[i] = self.trials
        self.record(pick, counts, ready)

    def record(self, pick, counts, ready):
        d = self.decision
        self.run.forecasts.append(
            {
                "step": len(self.run.actions),
                "floor": d.floor,
                "turn": d.turn,
                "choices": list(d.actions),
                "hp_sensitive": d.hp_sensitive,
                "results": [
                    line[:n].tolist() for line, n in zip(self.results, counts, strict=True)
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
        self.awaiting_second = np.zeros(n, bool)
        self.reward_mode = getattr(pilot, "reward_mode", None)
        self.reward_target = np.zeros(n, np.int32)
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
        if self.reward_mode:
            view = self.pilot.plan.rewards
            screen = obs["scalars"][:, view.s["decision_kind"]] == view.reward
            for i in np.flatnonzero(screen & (self.reward_target > 0)):
                panel, k, j = self.slots[i]
                panel.record_offer(k, j, obs, i, view, int(moves[i]))
        for i in np.flatnonzero(self.real & (obs["mask"].sum(1) > 1)):
            run = self.slots[i]
            s = self.pilot.guard.s
            state = obs["scalars"][i]
            if self.reward_mode and screen[i]:
                reward = silent_rewards.decision(obs, i, view, int(moves[i]), mode=self.reward_mode)
                if reward:
                    self.ready.extend(silent_rewards.RewardPanel(run, reward, self.trials).tasks())
                    self.active[i] = self.real[i] = False
                continue
            if self.pilot.heart is not None and state[s["floor"]] == 56:
                if not state[s["obs_overflow"]]:
                    turn = int(state[s["turn"]])
                    moves[i] = self.pilot.heart_move(run, turn, moves[i], self.trials)
                continue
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
            self.awaiting_second[i] = not self.real[i] and isinstance(owner[0].decision, DoubleBoss)
            if (
                self.reward_mode
                and not self.real[i]
                and isinstance(owner[0], silent_rewards.RewardPanel)
            ):
                self.reward_target[i] = owner[0].decision.target
            self.active[i] = True
            moves[i] = action

    def resolve_rewards(self, step, done):
        """Keep playing through intervening fights, offers and map transitions."""
        guard = self.pilot.guard
        scalars = step["scalars"]
        at_map = scalars[:, guard.s["decision_kind"]] == guard.choices["MAP"]
        floor = scalars[:, guard.s["floor"]]
        end = done | (at_map & (floor >= self.reward_target))
        for i in np.flatnonzero((self.reward_target > 0) & end):
            panel, k, j = self.slots[i]
            if done[i]:
                # The observation is already for a new game.
                stats = self.game.result(i)
                won = stats["heart_killed"]
                panel.complete(k, j, stats["floor"], won, stats["hp"] if won else 0, 0, self.ready)
            else:
                hp = int(scalars[i, guard.s["hp"]])
                potions = int(np.count_nonzero(step["potions"][i, :, guard.potion_id]))
                panel.complete(k, j, int(floor[i]), 1, hp, potions, self.ready)
            self.active[i] = False
            self.reward_target[i] = 0

    def resolve(self, step, done):
        """Keep double-boss samples alive across the map between the two combats."""
        simulated = self.active & ~self.real
        if self.reward_mode:
            simulated &= self.reward_target == 0
            self.resolve_rewards(step, done)
        if not simulated.any():
            return
        won, used, escaped = step["events"][:, self.events].T
        for i in np.flatnonzero(simulated & (used > 0)):
            panel, k, j = self.slots[i]
            panel.results[k, j, 2] += int(used[i])
        scalars = step["scalars"]
        at_map = scalars[:, self.pilot.rule.kind] == self.pilot.guard.choices["MAP"]
        finished = (won > 0) | (escaped > 0) | at_map
        if self.awaiting_second.any():
            # The first victory and the subsequent map are intermediate states.
            # Only read live slots. A death has already reset the observation.
            guard = self.pilot.guard
            entered = self.awaiting_second & ~done & (scalars[:, guard.s["floor"]] == 51)
            for i in np.flatnonzero(entered):
                panel, k, j = self.slots[i]
                panel.results[k, j, 3] = scalars[i, guard.s["hp"]]
                panel.results[k, j, 4] = np.count_nonzero(step["potions"][i, :, guard.potion_id])
            self.awaiting_second[entered | done] = False
            finished &= ~self.awaiting_second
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
def play(starts, variant, trials=4, batch=DEFAULT_BATCH, *, swap=False):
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


def write_rows(path, rows):
    """Only publish a complete gzip file, including when a run is interrupted."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        partial = Path(folder) / "rows.gz"
        with gzip.GzipFile(partial, mode="wb", mtime=0) as out:
            for row in rows:
                out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
        partial.replace(path)


def collect(starts, args):
    """Resume evaluation in complete, seed-checked blocks. Use one folder per policy."""
    info = {
        "variant": args.variant,
        "swap": args.swap,
        "trials": args.trials,
        "seed": args.seed,
        "split": "game" if args.game is not None else "train" if args.train else "eval",
    }
    size = len(starts)
    if args.batch != DEFAULT_BATCH:
        info["batch"] = args.batch
    if args.output_dir:
        size = 1024 if args.variant == "forecast" else 2048
        if args.variant in silent_rewards.MODES:
            size = 256
    for offset in range(0, len(starts), size):
        part = starts[offset : offset + size]
        path = args.output
        if args.output_dir:
            path = args.output_dir / f"{part[0][0]:05d}.jsonl.gz"
            if path.exists():
                with gzip.open(path, "rt", encoding="utf8") as f:
                    rows = list(map(json.loads, f))
                for (index, seed), row in zip(part, rows, strict=True):
                    if (
                        row["index"] != index
                        or row["game_seed"] != str(seed)
                        or row.get("batch", DEFAULT_BATCH) != args.batch
                        or any(row[key] != value for key, value in info.items())
                        or len(row["actions"]) != row["decisions"]
                    ):
                        raise ValueError(f"Mismatched checkpoint: {path}")
                print("resuming from", path, flush=True)
                yield from rows
                continue
        rows = play(part, args.variant, args.trials, args.batch, swap=args.swap)
        for row in rows:
            row.update(info)
        if path:
            write_rows(path, rows)
        yield from rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "variant",
        choices=VARIANTS,
        help="Card lookahead uses public samples in rewards. Research only: card_rng retains "
        "the real card stream, blind_cards retains all other hidden state, seeded_rewards both.",
    )
    p.add_argument("--trials", type=int, choices=range(2, 17), default=4)
    p.add_argument("--batch", type=positive, default=DEFAULT_BATCH)
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--output-dir", type=Path, help="Save or resume numbered evaluation shards")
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
    if args.output_dir and (args.train or args.game is not None):
        p.error("Use --output for a single game or training parents")
    torch.set_num_threads(1)
    if args.game is not None:
        starts = [(0, args.game)]
    else:
        starts = [
            (i, int(train_seed(args.seed, i, 0) if args.train else eval_seed(args.seed, i)))
            for i in range(args.start, args.start + args.games)
        ]
    rows = collect(starts, args)
    if len(starts) == 1:
        print(json.dumps(next(rows)))
    else:
        reached = dict.fromkeys((17, 33, 34, 50, 51, 55, 56), 0)
        kills = 0
        for row in rows:
            for floor in reached:
                reached[floor] += row["floor"] >= floor
            kills += row["heart_killed"]
        print(args.variant, len(starts), reached, "heart kills", kills)


if __name__ == "__main__":
    main()
