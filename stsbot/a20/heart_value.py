"""Score a *public* combat observation. No episode, seed or replay is an input."""

from dataclasses import asdict, dataclass

import numpy as np

from .characters import PROFILES
from .heart_action import advise, preference
from .heart_beam import HEART, PLAYER, HeartBeam, SpreadBeam, hand_buckets
from .heart_limits import SCALES as LIMITS
from .heart_limits import margins
from .review import V
from .spear import SpearSearch

# The units are damage to the Heart. The second column controls shrinkage towards
# the old evaluation when there are few matched observations of a feature.
SCALARS = {
    "hp": (5.5, 3),
    "hp_below_25": (0, 3),
    "boss_hp": (-1, 0.5),
    "exposed": (-0.85, 2),
    "danger": (0, 2),
    "energy": (9, 12),
    "hand": (2, 8),
    "calm": (17, 24),
    "wrath": (-13, 28),
    "divinity": (0, 32),
    "damage": (0, 0.6),
    "defense": (0, 1.8),
    "cheap": (0, 12),
    "block": (0, 2),
    "draw": (0, 1.5),
    "orbs": (0, 2),
}
POWER = len(SCALARS)
POTION = POWER + 2 * len(V["power"])
CARD = POTION + len(V["potion"])
FEATURES = [
    *SCALARS,
    *(f"{owner}/{name}" for owner in ("self", "enemy") for name in V["power"]),
    *(f"potion/{name}" for name in V["potion"]),
    *(f"hand/{name}" for name in V["card"]),
]
PRIOR = np.zeros(len(FEATURES))
SCALE = np.full(len(FEATURES), 18.0)
PRIOR[:POWER], SCALE[:POWER] = np.array(list(SCALARS.values())).T
for owner, powers in (("self", PLAYER), ("enemy", HEART)):
    for name, value in powers.items():
        PRIOR[FEATURES.index(f"{owner}/{name}")] = value
PRIOR[POTION + 1 : CARD] = 26
PRIOR[FEATURES.index("potion/FairyPotion")] = 110
PRIOR[FEATURES.index("potion/GhostInAJar")] = 100
SCALE[POTION:CARD] = 28
SCALE[CARD:] = 25
# Only these tables cross the boundary between replays and the learner.
TABLES = ("scalars", "monsters", "cards", "powers", "potions", "orbs")


def components(obs):
    """Dense scalars and sparse (feature, coefficient) pairs, shared by training and play.

    First ten slots are the hand. No draw order (including pos_known), random
    stream, action index, outcome, or identity of a recorded fight is a feature.
    """
    s = obs["scalars"]
    hp, block, energy = s[:, 4], s[:, 6], s[:, 7]
    incoming = np.maximum(0, s[:, 67] - block)
    stance = s[:, 61]
    hand = obs["cards"][:, :10]
    cost = hand[:, :, 6]
    usable = (hand[:, :, 1] == 1) & (cost >= -1)
    affordable = usable & (cost <= energy[:, None])
    defense = (np.maximum(0, hand[:, :, 10]) * affordable).sum(1)
    damage = (np.maximum(0, hand[:, :, 8]) * affordable).sum(1)
    danger = np.clip(incoming - defense, 0, hp + 8)
    dense = np.column_stack(
        (
            hp,
            np.minimum(hp, 25),
            obs["monsters"][:, 0, 3],
            np.minimum(incoming, hp + 8),
            danger,
            np.minimum(energy, 9),
            s[:, 12],
            stance == 1,
            stance == 2,
            stance == 3,
            np.minimum(damage, 200),
            np.minimum(defense, incoming + 5),
            (usable & (cost <= 1)).sum(1),
            np.minimum(block, s[:, 67] + 5),
            s[:, 13],
            obs["orbs"][:, :, 1].sum(1),
        )
    )
    powers = obs["powers"]
    owner = (powers[:, :, 0] != 0).astype(np.int32)
    power = POWER + owner * len(V["power"]) + powers[:, :, 1]
    amounts = np.clip(powers[:, :, 2], -6, 12)
    # Invincible is a remaining damage allowance, not a persistent buff.
    amounts[powers[:, :, 1] == V["power"].index("Invincible")] = 0
    potions = obs["potions"][:, :, 1]
    card_weight = np.where(affordable, 1.0, 0.3) * usable
    sparse = (
        (power, amounts),
        (POTION + potions, potions > 0),
        (CARD + hand[:, :, 0], card_weight),
    )
    return dense, sparse


def features(obs, *, limits=False):
    dense, sparse = components(obs)
    result = np.zeros((len(dense), len(FEATURES)))
    result[:, :POWER] = dense
    rows = np.arange(len(dense))[:, None]
    for ids, amounts in sparse:
        np.add.at(result, (rows, ids), amounts)
    return np.column_stack((result, margins(obs))) if limits else result


def score(obs, weights):
    """Gather only the active features for each simulated child."""
    return _score(components(obs), weights)


def _score(parts, weights):
    dense, sparse = parts
    result = dense @ weights[:POWER]
    for ids, amounts in sparse:
        result += (weights[ids] * amounts).sum(1)
    return result


def turn_position(turn):
    """Bound the effect of the visible turn number, including in long fights."""
    return np.clip((turn - 5.0) / 4.0, -1.0, 1.0)


def threatened_stance(state):
    """Return the current stance only for a visible attack covering HP and block."""
    if (
        not state[17]  # Runic Dome hides intent.
        and not state[31]  # Incomplete observation.
        and state[67] >= state[4] + state[6]
    ):
        return int(state[61])
    return None


def wrath_warning(state):
    return threatened_stance(state) == 2


@dataclass(frozen=True)
class Search:
    width: int = 12
    samples: int = 3
    horizon: int = 2
    depth: int = 12
    blend: float = 1.0
    pressure: float = 0.0
    spread: bool = False
    advice: float = 0.0
    assist: str | None = None
    matched: bool = False
    wrath_width: int = 0
    reserve: bool = False
    extra_stance: int | None = None

    def export(self):
        # Preserve the exact identity of recorded policies without these options.
        values = asdict(self)
        for key in ("spread", "advice", "assist", "matched", "wrath_width", "reserve"):
            if not values[key]:
                del values[key]
        if self.extra_stance is None:
            del values["extra_stance"]
        return values

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (self.width, self.samples, self.horizon, self.depth)
            )
            or not 0 < self.blend <= 1
            or not 0 <= self.pressure <= 3
            or type(self.spread) is not bool
            or not 0 <= self.advice <= 60
            or self.assist not in (None, "risk", "failure", "opening", "first_cards", "preserve")
            or type(self.matched) is not bool
            or (self.matched and not self.advice)
            or type(self.reserve) is not bool
            or (self.reserve and (not self.advice or self.matched))
            or type(self.wrath_width) is not int
            or (self.wrath_width != 0 and self.wrath_width <= self.width)
            or (
                self.extra_stance is not None
                and (
                    type(self.extra_stance) is not int
                    or self.extra_stance not in (0, 1, 3)
                    or not self.wrath_width
                )
            )
        ):
            raise ValueError("Invalid public search budget")


@dataclass(frozen=True)
class ValueModel:
    character: str
    weights: np.ndarray
    search: Search
    actions: dict[str, float] | None = None
    middle: "ValueModel | None" = None
    partial: np.ndarray | None = None
    turn_weights: np.ndarray | None = None
    limit_weights: np.ndarray | None = None

    def __post_init__(self):
        if self.character not in PROFILES:
            raise ValueError("Unknown character")
        for weights in (self.weights, self.partial):
            if weights is not None and (
                weights.shape != PRIOR.shape or not np.isfinite(weights).all()
            ):
                raise ValueError("Invalid Heart weights")
        if self.weights is None:
            raise ValueError("Missing Heart weights")
        if self.turn_weights is not None and (
            self.partial is not None
            or self.turn_weights.shape != (POWER,)
            or not np.isfinite(self.turn_weights).all()
        ):
            raise ValueError("Invalid turn-dependent Heart weights")
        if self.limit_weights is not None and (
            self.character != "watcher"
            or self.turn_weights is None
            or self.limit_weights.shape != (len(LIMITS),)
            or not np.isfinite(self.limit_weights).all()
        ):
            raise ValueError("Invalid public margin weights")
        if (self.actions is not None) != bool(self.search.advice) or (
            self.actions and not np.isfinite(list(self.actions.values())).all()
        ):
            raise ValueError("Inconsistent action preferences")
        if self.middle and (self.middle.character != self.character or self.middle.middle):
            raise ValueError("Invalid middle-turn model")
        if self.search.assist and self.character != "ironclad":
            raise ValueError("A survival assist requires the Ironclad policy")
        if self.search.wrath_width and self.character != "watcher":
            raise ValueError("A Wrath budget requires the Watcher")

    def for_turn(self, turn):
        return self.middle if self.middle and 4 <= turn <= 6 else self

    def export(self):
        def sparse(weights):
            return {k: float(v) for k, v in zip(FEATURES, weights, strict=True) if v}

        turns = self.turn_weights
        limits = self.limit_weights
        version = 3 if self.partial is not None else 2 if self.middle else 1
        return {
            "version": 5 if limits is not None else 4 if turns is not None else version,
            "character": self.character,
            "search": self.search.export(),
            "weights": sparse(self.weights),
            **({"partial": sparse(self.partial)} if self.partial is not None else {}),
            **(
                {"turn_weights": {k: float(v) for k, v in zip(SCALARS, turns, strict=True) if v}}
                if turns is not None
                else {}
            ),
            **(
                {"limit_weights": {k: float(v) for k, v in zip(LIMITS, limits, strict=True) if v}}
                if limits is not None
                else {}
            ),
            **({"actions": self.actions} if self.actions is not None else {}),
            **({"middle": self.middle.export()} if self.middle else {}),
        }

    @classmethod
    def load(cls, record):
        middle = record.get("middle")
        partial = record.get("partial")
        turns = record.get("turn_weights")
        limits = record.get("limit_weights")
        version = 3 if partial is not None else 2 if middle is not None else 1
        if (
            record["version"] != (5 if limits is not None else 4 if turns is not None else version)
            or not record["weights"].keys() <= set(FEATURES)
            or (partial is not None and not partial.keys() <= set(FEATURES))
            or (turns is not None and (partial is not None or not turns.keys() <= set(SCALARS)))
            or (limits is not None and (turns is None or not limits.keys() <= set(LIMITS)))
            or (middle is not None and middle.get("middle") is not None)
        ):
            raise ValueError("Unknown Heart model format")
        weights = np.array([record["weights"].get(k, 0) for k in FEATURES], dtype=float)
        return cls(
            record["character"],
            weights,
            Search(**record["search"]),
            record.get("actions"),
            cls.load(middle) if middle is not None else None,
            np.array([partial.get(k, 0) for k in FEATURES], dtype=float)
            if partial is not None
            else None,
            np.array([turns.get(k, 0) for k in SCALARS], dtype=float)
            if turns is not None
            else None,
            np.array([limits.get(k, 0) for k in LIMITS], dtype=float)
            if limits is not None
            else None,
        )


class LearnedBeam(HeartBeam):
    """The original public beam, with a fitted ranking for its simulated states."""

    characters = tuple(PROFILES)

    def __init__(self, game, model):
        super().__init__(game, "deep")
        if game.character != model.character or len(game.observe()["scalars"]) != 1:
            raise ValueError("Heart model requires one game of the matching character")
        self.model = model
        self.width = model.search.width
        self.trials = model.search.samples
        self.depth = model.search.depth
        self.carry_width = max(1, self.width // 2)
        self.middle = LearnedBeam(game, model.middle) if model.middle else None
        self.wide_calls = 0
        self.reserved = 0
        self.surviving = set()

    def choose(self):
        self.surviving.clear()
        state = self.game.observe()["scalars"][0]
        turn = int(state[9])
        # Only the current, visible turn can switch policies. Simulated turns
        # inside either search keep that search's own ranking and budget.
        if self.middle and 4 <= turn <= 6:
            before = self.middle.nodes
            prior = self.middle.wide_calls
            reserved = self.middle.reserved
            action = self.middle.choose()
            self.nodes += self.middle.nodes - before
            self.wide_calls += self.middle.wide_calls - prior
            self.reserved += self.middle.reserved - reserved
            return action
        config = self.model.search
        if config.wrath_width:
            stance = threatened_stance(state)
            widen = stance is not None and stance in (2, config.extra_stance)
            self.width = config.wrath_width if widen else config.width
            self.carry_width = max(1, self.width // 2)
            self.wide_calls += int(widen)
        self.turns = 4 - turn if turn <= 3 else self.model.search.horizon
        return super().choose()

    def _record(self, best, samples, first, scores, finished, dead):
        if self.model.search.assist == "preserve":
            # A surviving line supports an opening. A pruned opening is
            # unknown, never a certified loss.
            self.surviving.update(first[finished & ~dead])
        super()._record(best, samples, first, scores, finished, dead)

    def _search(self, turn, mask, legal):
        if self.model.search.reserve:
            obs = {k: v[0] for k, v in self.game.observe().items()}
            self.bonus = np.zeros(len(mask))
            if self.model.actions:
                logits = [preference(obs, action, self.model.actions) for action in legal]
                self.bonus[legal] = self.model.search.advice * np.tanh(logits)
        return super()._search(turn, mask, legal)

    def _bucket(self, out, value):
        keys = super()._bucket(out, value)
        return hand_buckets(out, keys) if self.model.search.spread else keys

    def _prune(self, sample, scores, bucket, opening, *, carry):
        if self.model.search.spread:
            keep = SpreadBeam._prune(self, sample, scores, bucket, opening, carry=carry)
        else:
            keep = super()._prune(sample, scores, bucket, opening, carry=carry)
        if not (carry and self.model.search.reserve) or len(keep) == len(scores):
            return keep
        # Give at most one otherwise lost opening per simulated world a chance
        # to reach the horizon. Never displace a retained line or change its score.
        groups = sample * len(self.bonus) + opening
        missing = np.flatnonzero(~np.isin(groups, groups[keep]))
        if not len(missing):
            return keep
        scores = scores[missing] + self.bonus[opening[missing]]
        ordered = missing[np.argsort(-scores, kind="stable")]
        _, first = np.unique(sample[ordered], return_index=True)
        self.reserved += len(first)
        return np.concatenate([keep, ordered[first]])

    def _select(self, best, legal):
        if not self.model.actions or self.model.search.reserve:
            return super()._select(best, legal)
        regret = self._regrets(best, legal)
        if regret is None:
            return None
        obs = {k: v[0] for k, v in self.game.observe().items()}
        return advise(
            obs,
            legal,
            regret.mean(0),
            self.model.actions,
            self.model.search.advice,
            matched=self.model.search.matched,
        )

    def _values(self, out):
        # HeartBeam adds these bonuses to carried boundaries itself. The learned
        # score already prices them, so subtract them once before returning.
        state = out["scalars"]
        incoming = np.maximum(0, state[:, 67] - state[:, 6])
        parts = components(out)
        value = _score(parts, self.model.weights)
        if self.model.turn_weights is not None:
            value += turn_position(state[:, 9]) * (parts[0] @ self.model.turn_weights)
        if self.model.limit_weights is not None:
            value += margins(out) @ self.model.limit_weights
        boundary = value + 0.62 * incoming - 9 * state[:, 7] - 2 * state[:, 12]
        # Only live children compete for the within-turn beam. The decision
        # being the last one in a real combat is never a runtime input.
        if self.model.partial is not None:
            value = _score(parts, self.model.partial)
        partial = value + 10 * np.minimum(state[:, 7], 9) + 3.5 * state[:, 12]
        blend = self.model.search.blend
        if blend < 1:
            base, merit, _ = super()._values(out)
            boundary = blend * boundary + (1 - blend) * base
            partial = blend * partial + (1 - blend) * merit
        pressure = self.model.search.pressure * out["monsters"][:, 0, 3]
        return boundary - pressure, partial - pressure, incoming


class HeartPlayer:
    """Attach a Heart-only policy to a live player, without access to any replay."""

    def __init__(self, game, base, model=None):
        self.game = game
        self.base = base
        self.beam = LearnedBeam(game, model) if model else None
        self.pulse = None
        if game.character == "watcher":
            self.pulse = SpearSearch(game)
            if model is None:
                self.beam = HeartBeam(game, "deep")
        self.floor = game.schema.col("scalars", "floor")
        self.turn = game.schema.col("scalars", "turn")
        self.overflow = game.schema.col("scalars", "obs_overflow")
        self.played = game.schema.col("scalars", "cards_played_this_turn")
        self.fallback = 0
        self.assist_calls = 0
        self.failure_checks = 0
        self.preserved = 0

    @property
    def nodes(self):
        return self.beam.nodes if self.beam else 0

    def __call__(self, obs, screen):
        if obs["scalars"][self.floor] != 56 or self.beam is None:
            return self.base(obs, screen)
        # Crowded Ironclad combats can exceed the observation table capacity.
        # Keep playing from the legal mask without applying learned overrides.
        if self.game.character != "watcher" and obs["scalars"][self.overflow]:
            self.fallback += 1
            return self.base(obs, screen)
        turn = int(obs["scalars"][self.turn])
        assist = None
        incumbent = None
        if isinstance(self.beam, LearnedBeam):
            assist = self.beam.model.for_turn(turn).search.assist
        if assist:
            # No hidden intent, even in the trial that intervenes before the
            # first warning. The failure check uses three synthetic worlds.
            state = obs["scalars"]
            if assist in ("opening", "first_cards", "preserve"):
                eligible = turn == 1 and not state[17]
                if assist != "opening":
                    eligible = eligible and state[self.played] < 2
            else:
                eligible = self.base.candidates(state)
            if not eligible or obs["mask"].sum() == 1:
                return self.base(obs, screen)
            if assist in ("failure", "preserve"):
                incumbent = self.base(obs, screen)
            if assist == "failure":
                self.failure_checks += 1
                if self.base.failure_if_played(incumbent) is None:
                    return incumbent
            self.assist_calls += 1
        if not isinstance(self.beam, LearnedBeam):
            self.beam.turns = 4 - turn if turn <= 3 else 2
        action = self.beam.choose()
        if assist and action is not None:
            if assist == "preserve" and incumbent in self.beam.surviving:
                self.preserved += int(incumbent != action)
                return incumbent
            self.failure_checks += 1
            if self.base.failure_if_played(action) is not None:
                action = None
        if action is not None:
            return action
        self.fallback += 1
        action = self.base(obs, screen) if incumbent is None else incumbent
        if self.pulse:
            action = self.pulse.reconsider(obs, self.pulse.protect(obs, action))
        return action
