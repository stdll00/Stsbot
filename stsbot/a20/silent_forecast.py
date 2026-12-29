"""Bounded, public-information Silent planning at A20 with the Heart enabled."""

from dataclasses import dataclass

import numpy as np
from sts_env import layout, train_seed

from .build import BOSSES
from .silent_credit import RewardView
from .silent_draft import DAMAGE
from .silent_map import PathView
from .tactics import LAYOUT, RELICS, SOURCE, VERB

# Avoid trading away hard-to-replace late-game cards for front-loaded damage.
PROTECTED = frozenset(
    {
        "Noxious Fumes",
        "Footwork",
        "After Image",
        "Apotheosis",
        "Corpse Explosion",
        "Malaise",
        "Wraith Form v2",
        "Adrenaline",
        "Bouncing Flask",
        "Dash",
        "Leg Sweep",
        "Crippling Poison",
        "Deadly Poison",
        "Catalyst",
    }
)
HP_TRIGGERS = frozenset({"Red Skull", "Meat on the Bone"})
ELITES = frozenset({"ELITE", "EMERALD"})
MAX_CHOICES = 3
DOUBLE_MODES = ("double", "guarded", "no_tiebreak")
BOSS_FLOORS = {"first": (50,), "split": (50, 51), **dict.fromkeys(DOUBLE_MODES, (50, 51))}


def pick_card(offer, prior, values):
    """A small residual over the usual reward choice, only for damage-poor Act I decks."""
    if not offer or not 1 <= offer["floor"] <= 15 or prior not in offer["choices"]:
        return prior
    base = offer["choices"].index(prior)
    if offer["names"][base] in PROTECTED or sum(offer["counts"].get(c, 0) for c in DAMAGE) >= 3:
        return prior
    scores = [
        values.get(card, 0.0) + 2 * upgraded
        for card, upgraded in zip(offer["names"], offer["up"], strict=True)
    ]
    best = int(np.argmax(scores))
    return offer["choices"][best] if scores[best] > max(0, scores[base]) + 2 else prior


def combat_options(obs, prior, ordered, *, idle):
    """Keep the actor first. Equivalent copies compete just once per target."""
    keep = []
    seen = set()
    for action in (prior, *ordered):
        if action < 0 or not obs["mask"][action]:
            continue
        verb, idx = VERB[action], SOURCE[action]
        if action != prior and not (
            verb in ("PLAY", "USE_POTION") or (verb == "END_TURN" and idle)
        ):
            continue
        if verb == "PLAY":
            # Ignore only the position in hand. Retain target, cost, upgrades,
            # temporary flags and card-specific counters such as Ritual Dagger.
            card = obs["cards"][idx]
            key = (
                verb,
                int(LAYOUT["tgt_row"][action]),
                card[:2].tobytes(),
                card[3:].tobytes(),
                obs["cards_b"][idx].tobytes(),
            )
        else:
            key = (verb, action)
        if key not in seen:
            seen.add(key)
            keep.append(int(action))
        if len(keep) == MAX_CHOICES:
            break
    return tuple(keep)


@dataclass(frozen=True)
class Decision:
    floor: int
    turn: int  # Zero means the choice of the next room.
    actions: tuple[int, ...]
    hp_sensitive: bool
    guarded: bool = False
    columns = 3  # survived, final HP, potions spent

    def seeds(self, step, trials):
        """A public, reproducible schedule, shared across alternatives at this decision."""
        if not 2 <= trials <= 16:
            raise ValueError("Expected 2 to 16 trials")
        return [
            int(train_seed(918442, 100 * self.floor + self.turn, 16 * step + k))
            for k in range(trials)
        ]

    def screen_size(self, trials):
        # On the map we can rule out a two-win lead after three of four
        # samples. Combat uses a shorter, heuristic first round.
        return max(2, (trials + 1) // 2) if self.turn else trials // 2 + 1

    def survivors(self, screen, trials):
        """Always retain the actor. Only charge extra draws to viable challengers."""
        remaining = trials - screen.shape[1]
        if remaining == 0:
            return list(range(len(screen)))
        keep = [0]
        base = screen[0]
        for k, candidate in enumerate(screen[1:], 1):
            if not self.turn:
                gain = candidate[:, 0].sum() - base[:, 0].sum()
                if 2 * (gain + remaining) >= trials:
                    keep.append(k)
                continue
            # Sample dominance is a budget heuristic, not a proof about unseen
            # draws. Don't prune on HP if a threshold can reverse the ordering.
            if self.hp_sensitive:
                hp = candidate[:, 1] != base[:, 1]
            else:
                hp = candidate[:, 1] > base[:, 1]
            if (hp | (candidate[:, 0] > base[:, 0]) | (candidate[:, 2] < base[:, 2])).any():
                keep.append(k)
        return keep

    def select(self, results):
        """Rows are actions, columns are worlds. Prefer the actor when the evidence is weak."""
        if self.guarded and results[0, :, 0].any():
            return 0
        return self.rank(results)

    def rank(self, results):
        wins, hp, used = results.sum(axis=1).T
        if not wins.any():
            # Saving a potion in a fight nobody survives has no continuation value.
            return 0
        draws = results.shape[1]
        # A potion is roughly six HP in the tie break. Avoid raw HP comparisons
        # with threshold relics. Never sacrifice a sampled win for extra HP.
        reserve = (0 if self.hp_sensitive else hp) - 6 * used
        best = max(range(len(results)), key=lambda j: (wins[j], reserve[j]))
        gain = wins[best] - wins[0]
        if self.turn == 0:
            # An elite also pays a relic, which this short horizon does not value.
            return best if 2 * gain >= draws else 0
        if gain > 0 or reserve[best] - reserve[0] >= 3 * draws:
            return best
        return 0


@dataclass(frozen=True)
class DoubleBoss(Decision):
    """From floor 50, play through both bosses in the same sampled world."""

    keep_ties: bool = False
    columns = 5  # also HP and occupied potion slots on entering the second fight

    def survivors(self, screen, trials):
        if screen.shape[1] == trials:
            return list(range(len(screen)))
        keep = [0]
        base = screen[0]
        for k, candidate in enumerate(screen[1:], 1):
            hp = candidate[:, 3] > base[:, 3]
            if self.hp_sensitive:
                hp = (candidate[:, 3] > 0) & (candidate[:, 3] != base[:, 3])
            # A potion consumed in fight two was still available at entry.
            if (hp | (candidate[:, 4] > base[:, 4]) | (candidate[:, 0] > base[:, 0])).any():
                keep.append(k)
        return keep

    def rank(self, results):
        wins, _, _, hp, potions = results.sum(axis=1).T
        arrived = (results[:, :, 3] > 0).sum(axis=1)
        # Do not let a large reserve compensate for fewer double clears.
        # With no double clear, an extra first clear still has a continuation.
        reserve = (0 if self.hp_sensitive else hp) + 6 * potions
        best = max(range(len(results)), key=lambda j: (wins[j], arrived[j], reserve[j]))
        if wins[best] > wins[0] or arrived[best] > arrived[0]:
            return best
        if self.keep_ties:
            return 0
        return best if reserve[best] - reserve[0] >= 3 * results.shape[1] else 0


class Forecast:
    """Plan only from the offered choices. Never ask for the episode's true seed."""

    def __init__(self, schema, values):
        self.rewards = RewardView(schema)
        self.paths = PathView(schema)
        self.guard = self.paths.guard
        self.s = self.guard.s
        self.values = values
        self.kill = [self.s[f"free_kill_plays_{i}"] for i in range(3)]

    def draft(self, obs, slot, prior):
        return pick_card(self.rewards.describe(obs, slot), prior, self.values)

    def decision(self, obs, slot, prior, ordered, previous, *, route, battle, boss_mode=None):
        s = self.s
        st = obs["scalars"][slot]
        if (
            st[s["ascension"]] != 20
            or not st[s["final_act"]]
            or st[s["obs_overflow"]]
            or st[s["runic_dome"]]
        ):
            return None
        kind = st[s["decision_kind"]]
        floor = int(st[s["floor"]])
        if route and kind == self.guard.choices["MAP"] and st[s["act"]] <= 2:
            turn = 0
            if previous == (floor, turn):
                return None
            view = self.paths.describe(obs, slot)
            if not view or prior not in view["choices"]:
                return None
            if view["names"][view["choices"].index(prior)] not in ELITES:
                return None
            exits = [
                a
                for a, name in zip(view["choices"], view["names"], strict=True)
                if name not in ELITES
            ]
            actions = (prior, *exits[: MAX_CHOICES - 1])
        elif kind == self.guard.choices["COMBAT_TURN"] and (
            battle or floor in BOSS_FLOORS.get(boss_mode, ())
        ):
            turn = int(st[s["turn"]])
            if previous == (floor, turn) or turn <= 0:
                return None
            room = self.paths.symbols[obs["paths"][slot, 0, self.guard.symbol]]
            if room not in ELITES and room != "BOSS":
                return None
            if not st[s["energy"]] and VERB[prior] == "END_TURN":
                return None
            if (layout.free_kill_mask(st[self.kill]) & obs["mask"][slot]).any():
                return None
            current = {k: v[slot] for k, v in obs.items()}
            idle = st[s["energy"]] <= 1 or st[s["cards_played_this_turn"]] > 0
            actions = combat_options(current, prior, ordered, idle=idle)
            actions = tuple(a for a in actions if not self.guard.restrict(current, a))
        else:
            return None
        if len(actions) < 2 or actions[0] != prior:
            return None
        sensitive = any(RELICS[r] in HP_TRIGGERS for r in obs["relics"][slot, :, 0] if r)
        # Divider scales with HP at the start of the Hexaghost encounter.
        sensitive |= floor < 16 and BOSSES[st[s["act_boss_id"]]] == "Hexaghost"
        guarded = boss_mode in ("guarded", "no_tiebreak") and turn > 0
        if boss_mode in DOUBLE_MODES and floor == 50:
            return DoubleBoss(
                floor, turn, actions, sensitive, guarded, keep_ties=boss_mode == "no_tiebreak"
            )
        return Decision(floor, turn, actions, sensitive, guarded)
