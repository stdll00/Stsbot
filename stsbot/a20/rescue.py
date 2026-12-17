"""Optional combat interventions using the visible hand and resampled worlds."""

import numpy as np
from sts_env import vocab_names

from .environment import CONFIG
from .keys import KeyGuard
from .tactics import CARDS, RELICS, SOURCE, VERB
from .turn import PatternSearch

END = int(np.flatnonzero(VERB == "END_TURN")[0])
DEFEND = CARDS.index("Defend_R")
REGRET = CARDS.index("Regret")
SHRUG = CARDS.index("Shrug It Off")
RETAIN = (RELICS.index("Ice Cream"), RELICS.index("Pocketwatch"))
SKULL = vocab_names()["event"].index("Knowing Skull") + 1
FAIRY = vocab_names()["potion"].index("FairyPotion") + 1
LIZARD = RELICS.index("Lizard Tail")
INVINCIBLE = vocab_names()["power"].index("Invincible") + 1


class Rescue:
    def __init__(self, game, policy, *, search=True):
        self.search = search
        self.game = game
        self.policy = policy
        self.keys = KeyGuard(game.schema)
        self.planner = PatternSearch(game)
        self.s = self.planner.s
        self.block = game.schema.col("cards", "block")
        self.failure = [
            game.schema.code("outcome", name) for name in ("DEATH", "STALLED", "TURN_CAP")
        ]

    def __call__(self, obs, screen):
        action = self.keys.choose(obs, screen, self.policy)
        s = self.s
        state = obs["scalars"]
        if (
            self.search
            and screen == self.game.schema.code("decision_kind", "EVENT")
            and state[s["event_id"]] == SKULL
        ):
            return self.leave_skull(obs, action)
        if not self.search and state[s["floor"]] != 56:
            return action
        if screen != self.planner.combat or state[s["runic_dome"]]:
            return action
        gap = int(state[s["incoming_max"]]) - int(state[s["block"]])
        if (
            self.search
            and state[s["cards_played_this_turn"]] >= CONFIG["turn_stall_plays"]
            and gap <= 0
            and action != END
            and obs["mask"][END]
            and self.failure_if_played(action) == "STALLED"
        ):
            return END
        if self.regret_risk(obs, action):
            return END
        if action == END and gap > 0:
            alt = self.defend(obs)
            if alt is not None:
                return alt
        if (
            self.search
            and state[s["act"]] == 4
            and gap >= state[s["hp"]]
            and not state[s["cards_played_this_turn"]]
        ):
            planned = int(self.planner.plan(np.array([True]))[0])
            if planned >= 0:
                return planned
        return action

    def regret_risk(self, obs, action):
        s = self.s
        state = obs["scalars"]
        gap = int(state[s["incoming_max"]]) - int(state[s["block"]])
        # Regret costs 1 HP per card at end of turn, ignoring block. Once
        # Invincible is spent, avoid a draw chain that could fill a lethal hand.
        return bool(
            gap <= 0
            and state[s["hand_size"]] < state[s["hp"]] <= 10
            and obs["mask"][END]
            and VERB[action] == "PLAY"
            and obs["cards"][SOURCE[action], 0] == SHRUG
            and REGRET in obs["cards"][: state[s["hand_size"]], 0]
            and ((obs["powers"][:, 1] == INVINCIBLE) & (obs["powers"][:, 2] == 0)).any()
        )

    def leave_skull(self, obs, action):
        """Reserve the visible HP cost of leaving if the next gold purchase traps us."""
        if VERB[action] != "CHOOSE_OPTION":
            return action
        offer = obs["options"][SOURCE[action]]
        # In the pinned engine option p0=5 buys gold, p2 is HP spent.
        # p0=7 leaves, paying the HP cost in p1.
        if offer[2] != 5 or FAIRY in obs["potions"][:, 1]:
            return action
        relics = obs["relics"]
        if ((relics[:, 0] == LIZARD) & (relics[:, 2] == 0)).any():
            return action
        hp = obs["scalars"][self.s["hp"]]
        for a in np.flatnonzero(obs["mask"]):
            if VERB[a] == "CHOOSE_OPTION":
                choice = obs["options"][SOURCE[a]]
                if choice[2] == 7 and choice[3] < hp <= int(choice[3]) + int(offer[4]):
                    return int(a)
        return action

    def failure_if_played(self, action):
        """Only act on a loss if the three resampled worlds agree on its cause."""
        env = self.game.env
        try:
            seeds = np.array([7919, 104729, 15485863], dtype=np.uint64)
            roots, failed = env.pool_roots(np.zeros(len(seeds), dtype=int), seeds, strict=False)
            if len(failed) or env.pool_stopped(roots).any():
                return None
            out = env.alloc_pool_block(len(seeds))
            env.pool_expand(roots, np.full(len(seeds), action), out)
            outcomes = out["outcome"]
            if (
                not out["error_code"].any()
                and not out["truncated"].any()
                and out["terminated"].all()
                and outcomes[0] in self.failure
                and (outcomes == outcomes[0]).all()
            ):
                return self.game.schema.enums["outcome"][outcomes[0]]
            return None
        finally:
            env.pool_clear()

    def defend(self, obs):
        """Only consider a spare Defend before passing, never spend a potion."""
        plays = [
            a
            for a in np.flatnonzero(obs["mask"])
            if VERB[a] == "PLAY" and obs["cards"][SOURCE[a], 0] == DEFEND
        ]
        if not plays or np.isin(obs["relics"][:, 0], RETAIN).any():
            return None
        best = int(max(plays, key=lambda a: obs["cards"][SOURCE[a], self.block]))
        return best if self.saves_hp(best, obs["scalars"][self.s["turn"]]) else None

    def saves_hp(self, action, turn):
        """Require a strict improvement by next turn in all three sampled worlds."""
        env = self.game.env
        s = self.s
        e = self.planner.e
        seeds = np.array([7919, 104729, 15485863], dtype=np.uint64)
        n = len(seeds)

        def invalid(out):
            return (
                any(out[k].any() for k in ("terminated", "truncated", "error_code"))
                or out["events"][:, e["combat_won"]].any()
            )

        try:
            roots, failed = env.pool_roots(np.zeros(n, dtype=int), seeds, strict=False)
            if len(failed) or env.pool_stopped(roots).any():
                return False
            both = env.alloc_pool_block(2 * n)
            children = env.pool_expand(np.tile(roots, 2), np.repeat([END, action], n), both)
            if invalid(both):
                return False
            before = both["scalars"][:n]
            after = both["scalars"][n:]
            if (after[:, s["turn"]] == turn).all():
                if not both["mask"][n:, END].all():
                    return False
                passed = env.alloc_pool_block(n)
                env.pool_expand(children[n:], np.full(n, END), passed)
                if invalid(passed):
                    return False
                after = passed["scalars"]
            return bool(
                (before[:, s["turn"]] == turn + 1).all()
                and (after[:, s["turn"]] == turn + 1).all()
                and (after[:, s["hp"]] > before[:, s["hp"]]).all()
            )
        finally:
            env.pool_clear()
