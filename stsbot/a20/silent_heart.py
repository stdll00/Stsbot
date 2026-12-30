"""Public-information Heart combat search for Silent at A20."""

import numpy as np

from .heart_beam import HeartBeam, V
from .silent_forecast import Decision
from .tactics import CARDS, SOURCE, VERB

HEART = V["monster"].index("CorruptHeart")


SCREEN = 16


def keep_actor(wins):
    # Preserve an established line if the frozen actor wins at least a third
    # of independent continuations. Do not switch back mid-fight.
    return wins is not None and 3 * wins >= SCREEN


class SilentBeam(HeartBeam):
    """Shared public search statistics for the two Act IV encounters."""

    characters = ("silent",)
    depth = 16

    def __init__(self, game):
        super().__init__(game, "deep")
        self.s = {c.name: c.offset for c in game.schema["scalars"].columns}
        self.monster = game.schema.col("monsters", "monster_id")

    def _begin(self):
        self.options = []
        self.alive = np.zeros((self.trials, len(self.allowed)), dtype=bool)
        self.victories = np.zeros_like(self.alive)

    def _record(self, best, samples, first, scores, finished, dead):
        super()._record(best, samples, first, scores, finished, dead)
        alive = finished & ~dead
        self.alive[samples[alive], first[alive]] = True
        won = alive & self._won
        self.victories[samples[won], first[won]] = True

    def _select(self, best, legal):
        regret = self._regrets(best, legal)
        if regret is None:
            return None
        average = regret.mean(0)
        self.options = [
            {
                "action": int(action),
                "covered": int(np.isfinite(best[:, action]).sum()),
                "survived": int(self.alive[:, action].sum()),
                "wins": int(self.victories[:, action].sum()),
                "regret": round(float(cost), 4),
            }
            for action, cost in zip(legal, average, strict=True)
        ]
        # A move pruned in every world should never beat an evaluated line.
        average[~np.isfinite(best[:, legal]).any(0)] = np.inf
        return int(legal[np.argmin(average)])


class SilentHeart(SilentBeam):
    """Rank attacks, setup and defense on the same three synthetic draws."""

    def __init__(self, game, follow=None):
        super().__init__(game)
        self.follow = follow
        self.screen = None
        player = {
            "After Image": 130,
            "Noxious Fumes": 70,
            "Thorns": 30,
            "Strength": 14,
            "Dexterity": 43,
            "IntangiblePlayer": 200,
            "Accuracy": 24,
            "Envenom": 55,
            "Infinite Blades": 25,
            "Next Turn Block": 10,
        }
        enemy = {"Poison": 6, "Strength": -24, "Weakened": 46}
        for owner, table in enumerate((player, enemy)):
            for name, weight in table.items():
                self.weights[owner, V["power"].index(name)] = weight

    def _values(self, out):
        value, _, incoming = super()._values(out)
        state, s = out["scalars"], self.s
        self._won = out["events"][:, self.clear] > 0
        value += 10 * state[:, s["hp"]]
        # Reward a small block buffer against Beat of Death, but leave energy
        # and cards for setup when the Heart is not attacking.
        partial = (
            value
            - 7 * incoming
            + 28 * state[:, s["energy"]]
            + 11 * state[:, s["hand_size"]]
            + 4 * np.minimum(6, state[:, s["block"]])
        )
        return value, partial, incoming

    def _search(self, turn, mask, legal):
        obs = self.game.observe()
        state = obs["scalars"][0]
        preferred = None
        if state[self.s["incoming_max"]] == 0:
            # The Heart is not attacking. A temporary strength reduction is
            # wasted here. Protect a free draw against the next beat.
            target = "Deflect" if state[self.s["block"]] < 2 else "Escape Plan"
            mask = mask.copy()
            for a in legal:
                if VERB[a] != "PLAY":
                    continue
                name = CARDS[obs["cards"][0, SOURCE[a], 0]]
                if name == "PiercingWail":
                    mask[a] = False
                    self.reason = "hold_wail"
                cost = obs["cards"][0, SOURCE[a], 6]
                if name == target and cost == 0 and preferred is None:
                    preferred = int(a)
        choice = super()._search(turn, mask, legal)
        if choice is not None and preferred is not None:
            # Never override a better survival or kill count for the free card.
            options = {o["action"]: o for o in self.options}
            old, new = options[choice], options[preferred]
            if (
                new["survived"] > 0
                and new["survived"] >= old["survived"]
                and new["wins"] >= old["wins"]
            ):
                self.reason = "beat_block" if target == "Deflect" else "covered_draw"
                return preferred
        return choice

    def _eligible(self, obs):
        state, s = obs["scalars"], self.s
        return not (
            state[s["ascension"]] != 20
            or not state[s["final_act"]]
            or state[s["floor"]] != 56
            or state[s["obs_overflow"]]
            or obs["monsters"][0, self.monster] != HEART
            or (obs["mask"] & self.allowed).sum() < 2
        )

    def choose(self):
        self._begin()
        if not self._eligible({k: v[0] for k, v in self.game.observe().items()}):
            return None
        self.reason = "heart_search"
        return super().choose()

    def _forecast(self, turn, prior):
        """Roll out only the student, with no nested search or real draw order."""
        env = self.game.env
        seeds = Decision(56, turn, (prior,), False).seeds(0, SCREEN)
        try:
            slots, failed = env.pool_roots([0] * SCREEN, seeds, strict=False)
            if len(failed) or env.pool_stopped(slots).any():
                return None
            wins = 0
            moves = np.full(SCREEN, prior, dtype=np.int32)
            for _ in range(100):
                out = env.alloc_pool_block(len(slots))
                env.pool_step(slots, moves, out)
                if out["error_code"].any() or out["truncated"].any():
                    return None
                won = out["events"][:, self.clear] > 0
                wins += int(won.sum())
                live = ~won & (out["terminated"] == 0)
                if not live.any():
                    break
                slots = slots[live]
                moves = self.follow({k: out[k][live] for k in self.game.schema.obs_tables})
            return wins
        finally:
            env.pool_clear()

    def plan(self, obs, prior):
        if not self._eligible(obs) or not 0 <= prior < len(obs["mask"]) or not obs["mask"][prior]:
            return None
        if keep_actor(self.screen) or self.game.env.pool_live:
            return None
        before = self.nodes
        pick = self.choose()
        if pick is None or not self.options:
            return None
        turn = int(obs["scalars"][self.s["turn"]])
        if self.screen is None and self.follow is not None and self.allowed[prior]:
            self.screen = self._forecast(turn, prior)
        keep = keep_actor(self.screen)
        return {
            "prior": int(prior),
            "pick": int(prior) if keep else pick,
            "search_pick": pick,
            "actor_wins": self.screen,
            "turn": turn,
            "horizon": self.turns,
            "samples": self.trials,
            "nodes": self.nodes - before,
            "reason": "keep_actor" if keep else self.reason,
            "options": self.options,
        }
