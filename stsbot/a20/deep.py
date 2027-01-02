"""Decide a fight by playing each option to the end of the battle in several resampled worlds."""

from dataclasses import dataclass

import numpy as np
from sts_env import layout

from .packed import PackedGreedy
from .student import TABLES

FIGHTS = ("COMBAT_TURN", "HAND_SELECT", "GRID_SELECT", "CARD_CHOICE")
# What the student reads. Copying the other tables for every simulated move is wasted.
READ = (*TABLES, "relics")
BOSS_FLOORS = (16, 33, 50, 51, 55, 56)
# Pool slots hold a full copy of the run (about 0.3 MB). Split larger batches.
LINES = 2048


@dataclass(frozen=True)
class Budget:
    """How many options and resampled worlds to compare for one decision."""

    worlds: tuple[int, ...]  # per round, each world is a new draw order
    boss_worlds: tuple[int, ...]
    late_worlds: tuple[int, ...] | None = None  # from the first Act 3 boss on, else as other bosses
    options: int | None = None  # the student's best moves, or every legal move
    keep: int = 3  # options that enter the second round, besides the policy's move
    margin: float = 0.0  # smallest average gain that replaces the policy's move
    cautious: bool = False  # rank by the gain minus its standard error


class FightScore:
    """Win this fight, then keep HP and potions."""

    steps = 500

    def __init__(self, schema):
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.e = {c.name: c.offset for c in schema["events"].columns}
        self.boss = schema.code("room_symbol", "BOSS")

    def start(self, state, _monsters):
        self.used = np.zeros(len(state))
        self.cost = np.where(state[:, self.s["room_kind"]] == self.boss, 0.02, 0.1)

    def __call__(self, ids, out):
        """Whether each line has ended, and its value if it has."""
        events = out["events"]
        self.used[ids] += events[:, self.e["potions_used"]]
        won = events[:, self.e["combat_won"]] > 0
        hp = out["scalars"][:, self.s["hp"]].clip(0, 80) / 80
        value = won * (1 + 0.35 * hp) - self.used[ids] * self.cost[ids]
        return won | _stopped(out), value

    def unfinished(self, ids, _out):
        return -self.used[ids] * self.cost[ids]


class GauntletScore:
    """Also play the second Act 3 boss and the Heart when they follow without a rest.

    A lost line still earns a little for the damage dealt, so hopeless fights
    prefer the closest attempt.
    """

    steps = 160

    def __init__(self, schema):
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.e = {c.name: c.offset for c in schema["events"].columns}
        self.monster_hp = schema.col("monsters", "hp")
        self.potion = schema.col("potions", "potion_id")

    def start(self, state, monsters):
        self.floor = state[:, self.s["floor"]].copy()
        self.dealt = np.zeros(len(state))
        enemy = monsters[:, :, self.monster_hp].clip(0).sum(1).clip(1)
        # Rough HP of the second boss and of the Heart.
        self.enemy = enemy + 400 * (self.floor == 50) + 800 * (self.floor == 55)

    def _health(self, out):
        state = out["scalars"]
        return state[:, self.s["hp"]].clip(0) / state[:, self.s["max_hp"]].clip(1)

    def __call__(self, ids, out):
        events, floor = out["events"], out["scalars"][:, self.s["floor"]]
        first = self.floor[ids]
        self.dealt[ids] += events[:, self.e["dmg_dealt"]]
        won = events[:, self.e["combat_won"]] > 0
        spire = first >= 55
        cleared = np.where(
            first == 50, (won & (floor == 51)) | (floor >= 52), won & (~spire | (floor >= 56))
        )
        boss = np.isin(first, (16, 33, 50, 51))
        hp_weight = np.select((boss, spire), (0.25, 0.05), 0.6)
        potion_weight = np.select((boss, spire), (0.04, 0.0), 0.08)
        potions = (out["potions"][:, :, self.potion] > 0).sum(1)
        win = 1 + hp_weight * self._health(out) + potion_weight * potions
        loss = 0.25 * ((first == 50) & (floor == 51)) + 0.15 * ((first == 55) & (floor >= 56))
        loss = loss + 0.12 * (self.dealt[ids] / self.enemy[ids]).clip(max=1)
        return cleared | _stopped(out), np.where(cleared, win, loss)

    def unfinished(self, _ids, out):
        return 0.3 + 0.3 * self._health(out)


def _stopped(out):
    # An engine limit in one resampled world counts as a loss there. Runs.step still
    # rejects any error in the real game.
    return (out["terminated"] > 0) | (out["truncated"] > 0) | (out["error_code"] != 0)


# Fixed on separate development seeds before the runs reported in experiments/deep-battles.
SETTINGS = {
    "defect": (Budget((16,), (16,), margin=0.005), FightScore),
    "watcher": (Budget((4, 8), (8, 16), options=4, cautious=True), GauntletScore),
}


class DeepBattles:
    """Replace the policy's move only when another option clearly does better.

    The student plays every continuation, so one decision costs hundreds of
    greedy moves. The engine redraws all hidden information in each world, and
    all options of a decision share the same worlds.
    """

    def __init__(self, games, student, budget=None):
        if games.character not in SETTINGS:
            raise ValueError(f"Deep search is not available for {games.character}")
        default, score = SETTINGS[games.character]
        self.games = games
        self.budget = budget or default
        self.score = score(games.schema)
        self.encode = student.encoder(games.schema)
        self.greedy = PackedGreedy(student)
        self.s = self.score.s
        self.kinds = [games.schema.code("decision_kind", k) for k in FIGHTS]
        self.moves = 0  # simulated moves, for benchmarks
        # The student's answers by public state, from this call and the one before. The next
        # decision of a turn plays many of the same lines again.
        self.known, self.before = {}, {}

    def apply(self, obs, active, chosen, choices, logits):
        """Improve ``chosen`` in place for the slots that are in a fight."""
        self.before, self.known = self.known, {}
        state = obs["scalars"]
        fight = np.isin(state[:, self.s["decision_kind"]], self.kinds)
        fight &= state[:, self.s["turn"]] > 0
        slots = np.flatnonzero(active & fight & (obs["mask"].sum(1) > 1))
        floor = state[slots, self.s["floor"]]
        boss = np.isin(floor, BOSS_FLOORS)
        late = boss & (floor >= 50) if self.budget.late_worlds else np.zeros(len(slots), bool)
        for group, worlds in (
            (slots[~boss], self.budget.worlds),
            (slots[boss & ~late], self.budget.boss_worlds),
            (slots[late], self.budget.late_worlds),
        ):
            options = [self._options(obs, i, chosen[i], choices, logits) for i in group]
            for part in _split([len(o) * max(worlds) for o in options]):
                self._decide(obs, group[part], [options[k] for k in part], worlds, chosen)

    def _options(self, obs, i, prior, choices, logits):
        """The policy's move first, then the alternatives."""
        legal = np.flatnonzero(obs["mask"][i])
        if self.budget.options is None:
            others = legal
        else:
            order = logits[i].argsort(descending=True, stable=True)[: self.budget.options]
            others = choices.actions[i, order].numpy()
            others = others[others >= 0]
            if obs["mask"][i, layout.END_TURN]:
                others = np.append(others, layout.END_TURN)
        return np.array(list(dict.fromkeys([int(prior), *map(int, others)])))

    def _decide(self, obs, slots, options, worlds, chosen):
        values = [np.empty((len(o), 0)) for o in options]
        for step, count in enumerate(worlds):
            if step:
                for k, v in enumerate(values):
                    if len(v) > 1:
                        best = np.argsort(-v.mean(1), kind="stable")[: self.budget.keep]
                        keep = np.union1d(best, [0])
                        options[k], values[k] = options[k][keep], v[keep]
            open_ = [k for k, o in enumerate(options) if len(o) > 1]
            if not open_:
                return
            found = self._futures(
                obs, slots[open_], [options[k] for k in open_], 1000 * step + np.arange(count)
            )
            for k, v in zip(open_, found, strict=True):
                if v is None:
                    options[k] = options[k][:1]
                    values[k] = values[k][:1]
                else:
                    values[k] = np.concatenate((values[k], v), 1)
        for slot, moves, v in zip(slots, options, values, strict=True):
            chosen[slot] = moves[self._pick(v)]

    def _pick(self, values):
        """Compare in the same worlds. Require a gain above one standard error."""
        if len(values) < 2:
            return 0
        gain = values[1:] - values[:1]
        mean = gain.mean(1)
        error = gain.std(1, ddof=1) / np.sqrt(gain.shape[1])
        rank = mean - error if self.budget.cautious else mean
        rank = np.where((mean > error) & (mean > self.budget.margin), rank, -np.inf)
        best = int(rank.argmax())
        return best + 1 if np.isfinite(rank[best]) else 0

    def seeds(self, turns, worlds):
        """Synthetic draw orders from public numbers. Never use the run seed or slot ID."""
        return (9707533 + 104729 * turns[:, None] + 7919 * worlds).astype(np.uint64)

    def _futures(self, obs, slots, options, worlds):
        """Value of each option in each world, or None if a slot cannot be resampled."""
        env, state = self.games.env, obs["scalars"]
        n = len(worlds)
        seeds = self.seeds(state[slots, self.s["turn"]].astype(np.int64), worlds)
        try:
            roots, failed = env.pool_roots(np.repeat(slots, n), seeds.ravel(), strict=False)
            valid = ~env.pool_stopped(roots)
            valid[failed] = False
            valid = valid.reshape(-1, n).all(1)
            owner = np.repeat(np.arange(len(slots)), [len(o) for o in options])
            keep = valid[owner]
            if not keep.any():
                return [None] * len(slots)
            moves = np.repeat(np.concatenate(options)[keep], n)
            parents = roots.reshape(-1, n)[owner[keep]].ravel()
            values = np.full((len(owner), n), np.nan)
            values[keep] = self._rollout(
                parents, moves, obs, np.repeat(slots[owner[keep]], n)
            ).reshape(-1, n)
        finally:
            env.pool_clear()
        return [values[owner == k] if valid[k] else None for k in range(len(slots))]

    def _rollout(self, roots, moves, obs, rows):
        """Play each line to the end of the fight with the greedy student."""
        env, score = self.games.env, self.score
        score.start(obs["scalars"][rows], obs["monsters"][rows])
        values = np.zeros(len(roots))
        ids = np.arange(len(roots))
        block = env.alloc_pool_block(len(roots))  # the engine writes whole rows: one is enough
        for depth in range(score.steps):
            out = {k: v[: len(ids)] for k, v in block.items()}
            if depth == 0:
                lines = env.pool_expand(roots, moves, out)
                env.pool_release(np.unique(roots))
            else:
                env.pool_step(lines[ids], moves, out)
            self.moves += len(ids)
            done, value = score(ids, out)
            values[ids[done]] = value[done]
            live = np.flatnonzero(~done)
            if depth == score.steps - 1:
                values[ids[live]] = score.unfinished(ids, out)[live]
            if not len(live):
                break
            ids = ids[live]
            legal = out["mask"][live]
            moves = legal.argmax(1)
            choose = np.flatnonzero(legal.sum(1) > 1)
            if len(choose):
                # Worlds that have not diverged yet, and orders of the same plays that
                # meet again, show the student one public state. Evaluate it once.
                public = _digest(out["hashes"][live[choose]])
                states, first, back = np.unique(public, return_index=True, return_inverse=True)
                moves[choose] = self._replies(states.tolist(), out, live[choose[first]])[back]
        return values

    def _replies(self, states, out, rows):
        """The student's move in each state, asked only where it has not answered yet."""
        known, before = self.known, self.before
        replies = [known.get(s, before.get(s, -1)) for s in states]
        new = [k for k, move in enumerate(replies) if move < 0]
        if new:
            ask = rows[new]
            x = self.encode({k: out[k][ask] for k in READ})
            for k, move in zip(new, x.engine_actions(self.greedy(x)).tolist(), strict=True):
                replies[k] = move
        known.update(zip(states, replies, strict=True))
        return np.array(replies)


MIX = np.random.default_rng(0).integers(1, 2**63, 64, dtype=np.uint64) | np.uint64(1)


def _digest(hashes):
    """Fold the engine's hash of each public table into one number per state."""
    words = np.ascontiguousarray(hashes).reshape(len(hashes), -1).view(np.uint64)
    words = words * MIX[: words.shape[1]]
    return ((words ^ (words >> np.uint64(29))) * MIX[-1]).sum(1).view(np.int64)


def _split(sizes):
    """Group consecutive decisions so that no batch exceeds LINES unless one does alone."""
    parts, total = [], 0
    for i, size in enumerate(sizes):
        if not parts or total + size > LINES:
            parts.append([])
            total = 0
        parts[-1].append(i)
        total += size
    return parts
