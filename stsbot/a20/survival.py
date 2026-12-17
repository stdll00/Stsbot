"""Keep the learned choice unless a public warning is confirmed by rollouts."""

import numpy as np

from .environment import CONFIG
from .rescue import END, SKULL, Rescue
from .tactics import VERB


class Survival(Rescue):
    """Check the proposed action before overriding it, including automatic turn ends."""

    def __init__(self, game, policy):
        super().__init__(game, policy)
        schema = game.schema
        self.event = schema.code("decision_kind", "EVENT")

    def candidates(self, state):
        """Same public prefilter for live play and batches of recorded decisions."""

        def col(name):
            return state[..., self.s[name]]

        kind = col("decision_kind")
        return ((kind == self.event) & (col("event_id") == SKULL)) | (
            (kind == self.planner.combat)
            & (col("runic_dome") == 0)
            & (
                (col("incoming_max") >= col("hp") + col("block"))
                | (col("hp") <= 5)
                | (col("cards_played_this_turn") >= CONFIG["turn_stall_plays"])
                | (col("turn") >= CONFIG["turn_cap"] - 3)
                | ((col("floor") == 56) & (col("hp") <= 10))
            )
        )

    def __call__(self, obs, screen):
        action = self.keys.choose(obs, screen, self.policy)
        if not self.candidates(obs["scalars"]):
            return action
        return self.adjust(obs, action)[0]

    def adjust(self, obs, action):
        state = obs["scalars"]
        s = self.s
        if state[s["decision_kind"]] == self.event:
            return self.leave_skull(obs, action), "skull"
        if obs["mask"].sum() == 1:
            return action, None
        if self.regret_risk(obs, action):
            return END, "regret"
        if state[s["turn"]] >= CONFIG["turn_cap"] - 3:
            planned = int(self.planner.plan(np.array([True]))[0])
            if planned >= 0:
                return planned, "limit"
        if VERB[action] not in ("PLAY", "END_TURN", "USE_POTION"):
            return action, None
        failure = self.failure_if_played(action)
        if failure is None:
            return action, None
        if (
            failure == "STALLED"
            and obs["mask"][END]
            and state[s["incoming_max"]] <= state[s["block"]]
        ):
            return END, "stall"
        planned = int(self.planner.plan(np.array([True]))[0])
        if planned >= 0 and planned != action and self.failure_if_played(planned) is None:
            return planned, "lethal"
        return action, None
