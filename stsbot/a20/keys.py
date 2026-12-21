"""Avoid forfeiting the last public opportunity to collect a Heart key in Act 3."""

import numpy as np
from sts_env import vocab_names

from .tactics import REWARDS, SOURCE, VERB


class KeyGuard:
    def __init__(self, schema):
        self.schema = schema
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.choices = {
            k: schema.code("decision_kind", k)
            for k in ("MAP", "COMBAT_TURN", "COMBAT_REWARD", "CAMPFIRE")
        }
        self.emerald = schema.code("room_symbol", "EMERALD")
        self.symbol = schema.col("paths", "symbol")
        self.green = schema.col("paths", "green_key")
        self.smoke = vocab_names()["potion"].index("SmokeBomb") + 1
        self.recall = vocab_names()["campfire_option"].index("RecallOption") + 1
        self.sapphire = REWARDS.index("SAPPHIRE_KEY")
        self.potion_id = schema.col("potions", "potion_id")

    def restrict(self, obs, action):
        """Return a reason and a new legal mask only if the selected action forfeits a key."""
        state = obs["scalars"]
        s = self.s
        if state[s["act"]] != 3:
            return None
        kind = state[s["decision_kind"]]
        floor = state[s["floor"]]
        verb = VERB[action]
        if kind == self.choices["COMBAT_TURN"]:
            # room_kind is ELITE even at a burning elite. The underfoot map
            # symbol distinguishes it from a regular elite.
            if (
                state[s["emerald_key"]]
                or verb != "USE_POTION"
                or obs["paths"][0, self.symbol] != self.emerald
                or obs["potions"][SOURCE[action], self.potion_id] != self.smoke
            ):
                return None
            keep = obs["mask"].copy()
            for a in np.flatnonzero(keep):
                if (
                    VERB[a] == "USE_POTION"
                    and obs["potions"][SOURCE[a], self.potion_id] == self.smoke
                ):
                    keep[a] = 0
            return ("smoke", keep) if keep.any() else None
        if kind == self.choices["MAP"] and not state[s["emerald_key"]] and verb == "CHOOSE_OPTION":
            reason = "route"
            # 1 means reachable with available flights, 2 means unreachable.
            if obs["paths"][SOURCE[action] + 1, self.green] != 2:
                return None
            options = [
                a
                for a in np.flatnonzero(obs["mask"])
                if VERB[a] == "CHOOSE_OPTION" and obs["paths"][SOURCE[a] + 1, self.green] == 1
            ]
        elif (
            kind == self.choices["CAMPFIRE"]
            and floor >= 49
            and not state[s["ruby_key"]]
            and verb == "CHOOSE_OPTION"
        ):
            reason = "ruby"
            options = self._offers(obs, "CAMPFIRE", self.recall)
        elif (
            kind == self.choices["COMBAT_REWARD"]
            and floor >= 43
            and not state[s["sapphire_key"]]
            and verb in ("CONFIRM", "CHOOSE_OPTION")
        ):
            if verb == "CHOOSE_OPTION" and REWARDS[obs["options"][SOURCE[action], 1]] != "RELIC":
                return None
            reason = "sapphire"
            options = self._offers(obs, "REWARD", self.sapphire)
        else:
            return None
        if not options or action in options:
            return None
        keep = np.zeros_like(obs["mask"])
        keep[options] = 1
        return reason, keep

    def _offers(self, obs, kind, content):
        code = self.schema.code("option_kind", kind)
        return [
            a
            for a in np.flatnonzero(obs["mask"])
            if VERB[a] == "CHOOSE_OPTION"
            and tuple(obs["options"][SOURCE[a], :2]) == (code, content)
        ]

    def choose(self, obs, screen, policy):
        action = policy(obs, screen)
        change = self.restrict(obs, action)
        if change is None:
            return action
        return policy(dict(obs, mask=change[1]), screen)

    def candidates(self, obs):
        """Only screens where a legal action could still forfeit a key."""
        raw = obs["scalars"]
        s = self.s
        kind, floor = raw[:, s["decision_kind"]], raw[:, s["floor"]]
        green = raw[:, s["emerald_key"]] == 0
        return (raw[:, s["act"]] == 3) & (
            (green & (kind == self.choices["MAP"]))
            | (
                green
                & (kind == self.choices["COMBAT_TURN"])
                & (obs["paths"][:, 0, self.symbol] == self.emerald)
                & (obs["potions"][:, :, self.potion_id] == self.smoke).any(1)
            )
            | ((kind == self.choices["CAMPFIRE"]) & (floor >= 49) & (raw[:, s["ruby_key"]] == 0))
            | (
                (kind == self.choices["COMBAT_REWARD"])
                & (floor >= 43)
                & (raw[:, s["sapphire_key"]] == 0)
            )
        )

    def training_view(self, obs):
        """Mask unsafe choices before PPO samples or records a log probability."""
        mask = None
        for i in np.flatnonzero(self.candidates(obs)):
            row = {k: v[i] for k, v in obs.items()}
            for action in np.flatnonzero(row["mask"]):
                if self.restrict(row, action) is not None:
                    if mask is None:
                        mask = obs["mask"].copy()
                    mask[i, action] = 0
        if mask is None:
            return obs
        if not mask.any(1).all():
            raise ValueError("Key constraints removed all legal choices")
        return dict(obs, mask=mask)

    def correct(self, obs, active, moves, infer):
        """Re-score only the affected slots, exactly as in single-game play."""
        retry, masks = [], []
        for i in np.flatnonzero(active & self.candidates(obs)):
            change = self.restrict({k: v[i] for k, v in obs.items()}, moves[i])
            if change:
                retry.append(i)
                masks.append(change[1])
        if retry:
            subset = {k: v[retry] for k, v in obs.items()}
            subset["mask"] = np.stack(masks)
            moves[retry] = infer(subset)
