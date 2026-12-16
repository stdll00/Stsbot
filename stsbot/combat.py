"""A0 Ironclad starter combat against a single Cultist or Jaw Worm."""

from dataclasses import dataclass

import numpy as np
import sts_env
from sts_env import layout

END, STRIKE, DEFEND, BASH = range(4)
ACTIONS = ("End", "Strike", "Defend", "Bash")
ENCOUNTERS = ("Cultist", "Jaw Worm")
START_HP = 80

# Apotheosis vocabulary IDs start at one. The hand rows are always the first ten.
_NAMES = sts_env.vocab_names()
_CARD_IDS = np.array([_NAMES["card"].index(c) + 1 for c in ("Strike_R", "Defend_R", "Bash")])
_JAW_WORM = _NAMES["monster"].index("JawWorm") + 1
_VULNERABLE = _NAMES["power"].index("Vulnerable") + 1
_STRENGTH = _NAMES["power"].index("Strength") + 1
_PLAYS = np.array(
    [[layout.play(i, 0), layout.play(i), layout.play(i, 0)] for i in range(layout.MAX_HAND)]
)


@dataclass
class State:
    hp: np.ndarray
    block: np.ndarray
    energy: np.ndarray
    turn: np.ndarray
    jaw_worm: np.ndarray
    enemy_hp: np.ndarray
    enemy_block: np.ndarray
    incoming: np.ndarray
    vulnerable: np.ndarray
    strength: np.ndarray
    hand: np.ndarray
    draw: np.ndarray
    copies: np.ndarray
    native_ids: np.ndarray
    damage: np.ndarray

    @property
    def legal(self):
        return self.copies > 0

    def features(self):
        """Public information only. Pile counts are independent of shuffle order."""
        return np.column_stack(
            [
                self.hp / START_HP,
                self.block / 15,
                self.energy / 3,
                self.turn / 10,
                self.jaw_worm,
                self.enemy_hp / 50,
                self.enemy_block / 10,
                self.incoming / 15,
                (self.incoming - self.block).clip(min=0) / 15,
                self.vulnerable / 2,
                self.strength / 6,
                self.hand / [3, 3, 1],
                self.draw / [5, 4, 1],
            ]
        ).astype(np.float32)


@dataclass
class Transition:
    hp_delta: np.ndarray
    won: np.ndarray
    done: np.ndarray
    final_hp: np.ndarray

    def reward(self, hp_weight: float) -> np.ndarray:
        return (3.0 * self.won + hp_weight * self.hp_delta / START_HP).astype(np.float32)


class Combat:
    """One simultaneous fight per slot. The engine automatically replaces ended fights."""

    def __init__(self, size: int, seed: int, *, episode_seeds=None):
        self.env = sts_env.VecEnv(
            num_envs=size,
            num_threads=1,
            seed=seed,
            config={
                "illegal": "raise",
                "sts": {
                    "character": "ironclad",
                    "episode": "combat",
                    "ascension": 0,
                    "sampler": "uniform",
                    "encounters": list(ENCOUNTERS),
                    "hp": START_HP,
                    "max_hp": START_HP,
                },
            },
        )
        self.schema = self.env.schema()
        self.ring = self.env.alloc_ring(T=2)
        self.slot = 0
        self.rows = np.arange(size)
        if episode_seeds is not None:
            for i, value in enumerate(episode_seeds):
                self.env.set_seed_queue(i, [value])
        self.env.reset()
        if episode_seeds is not None and not np.array_equal(
            self.env.episode_seeds(), episode_seeds
        ):
            raise ValueError("The engine did not start the requested evaluation seeds")
        self.state = self._observe()

    def _column(self, table, name):
        return self.ring[table][self.slot, ..., self.schema.col(table, name)]

    def _observe(self):
        # Do not keep views into the two-slot ring. A later step reuses this slot.
        def player(name):
            return self._column("scalars", name).copy()

        def enemy(name):
            return self._column("monsters", name)[:, 0].copy()

        def power(power_id):
            owned = self._column("powers", "owner") == self.schema.code("power_owner", "MON0")
            match = self._column("powers", "power_id") == power_id
            return (self._column("powers", "amount") * (owned & match)).sum(axis=1)

        ids = self._column("cards", "card_id")
        in_hand = ids[:, : layout.MAX_HAND, None] == _CARD_IDS
        # Aggregate identical copies for PPO. Retain multiplicities for the random baseline.
        mask = self.ring["mask"][self.slot]
        playable = in_hand & (mask[:, _PLAYS] != 0)
        copies = np.column_stack((mask[:, layout.END_TURN], playable.sum(axis=1)))
        if not np.array_equal(copies.sum(axis=1), mask.sum(axis=1)) or not copies.any(axis=1).all():
            raise RuntimeError("Unexpected action outside the single-enemy starter deck")
        slots = playable.argmax(axis=1)
        first = _PLAYS[slots, np.arange(3)]
        native_ids = np.column_stack((np.full(len(ids), layout.END_TURN), first))
        damage = np.zeros_like(native_ids)
        damage[:, 1:] = self.ring["hand_dmg"][self.slot, self.rows[:, None], slots, 0]
        damage[copies == 0] = 0

        draw_rows = self._column("cards", "loc") == self.schema.code("loc", "DRAW")
        counts = self._column("cards", "count") * draw_rows
        draw = ((ids[..., None] == _CARD_IDS) * counts[..., None]).sum(axis=1)
        return State(
            hp=player("hp"),
            block=player("block"),
            energy=player("energy"),
            turn=player("turn"),
            jaw_worm=enemy("monster_id") == _JAW_WORM,
            enemy_hp=enemy("hp"),
            enemy_block=enemy("block"),
            incoming=enemy("intent_dmg").clip(min=0) * enemy("intent_hits"),
            vulnerable=power(_VULNERABLE),
            strength=power(_STRENGTH),
            hand=in_hand.sum(axis=1),
            draw=draw,
            copies=copies,
            native_ids=native_ids,
            damage=damage.clip(min=0),
        )

    def step(self, actions: np.ndarray) -> Transition:
        actions = np.asarray(actions)
        if (
            actions.shape != self.rows.shape
            or not np.issubdtype(actions.dtype, np.integer)
            or (actions < 0).any()
            or (actions >= len(ACTIONS)).any()
            or not self.state.legal[self.rows, actions].all()
        ):
            raise ValueError("Expected one legal action per combat")
        self.slot = 1 - self.slot
        self.env.step(self.state.native_ids[self.rows, actions], out_slot=self.slot)
        if self.ring["error_code"][self.slot].any() or self.ring["truncated"][self.slot].any():
            raise RuntimeError("Engine error or truncated combat, discarding incomplete experiment")

        # At a terminal step the new observation already belongs to the next fight.
        done = self.ring["terminated"][self.slot].astype(bool)
        won = self._column("events", "combat_won").astype(bool)
        if not np.array_equal(done, won | self._column("events", "death").astype(bool)):
            raise RuntimeError("Unexpected combat outcome")
        result = Transition(
            hp_delta=self._column("events", "hp_healed") - self._column("events", "hp_lost"),
            won=won,
            done=done,
            final_hp=self._column("ep_stats", "hp").copy(),
        )
        self.state = self._observe()
        return result
