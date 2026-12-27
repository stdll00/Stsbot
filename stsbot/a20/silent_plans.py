"""Public Silent boss decisions and a switch rule fitted from paired fight results."""

import numpy as np
from sts_env import vocab_names

from .silent_lethal import POWER
from .tactics import CARDS, SOURCE, VERB

BOSSES = ("", *vocab_names()["encounter"])
POTIONS = ("", *vocab_names()["potion"])
KEYS = {"Wraith Form v2", "PiercingWail", "Malaise", "Catalyst", "Burst", "Blur"}
FLOORS = {"Champ": 33, "Automaton": 33, "Time Eater": 50}
ALL_BOSSES = {**FLOORS, "Collector": 33, "Donu and Deca": 50, "Awakened One": 50}


def label(obs, action):
    verb = str(VERB[action])
    if verb in ("PLAY", "SELECT_CARD"):
        return CARDS[obs["cards"][0, SOURCE[action], 0]]
    if verb == "USE_POTION":
        return "potion/" + POTIONS[obs["potions"][0, SOURCE[action], 1]]
    return verb


class BossPlans:
    """Spend one full-fight comparison at the first critical choice per encounter."""

    def __init__(self, schema, *, threat=False):
        self.threat = threat
        self.floors = ALL_BOSSES if threat else FLOORS
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.retain = schema.code("select_purpose", "RETAIN")

    def window(self, obs, prior):
        state, s = obs["scalars"][0], self.s
        boss = BOSSES[state[s["act_boss_id"]]]
        if (
            self.floors.get(boss) != state[s["floor"]]
            or state[s["ascension"]]
            or state[s["obs_overflow"]]
            or obs["mask"][0].sum() < 2
        ):
            return None
        if self.threat:
            # Spend the same budget later, when the immediate hit could be fatal.
            if (
                state[s["decision_kind"]] == self.combat
                and not state[s["runic_dome"]]
                and state[s["incoming_max"]] >= state[s["hp"]] + state[s["block"]]
            ):
                return "threat"
            return None
        if state[s["decision_kind"]] != self.combat:
            if state[s["select_purpose"]] == self.retain and any(
                label(obs, a) in KEYS for a in np.flatnonzero(obs["mask"][0])
            ):
                return "retain"
            return None
        turn = int(state[s["turn"]])
        powers = {(i, POWER[p]): int(n) for i, p, n in obs["powers"][0, :, :3] if p}
        card = label(obs, prior)
        if boss == "Time Eater":
            # The current turn can stop, spend the 12th play, or leave more room.
            if powers.get((1, "Time Warp"), 0) >= 8:
                return "clock"
            return None
        if card in KEYS:
            return "timing"
        if boss == "Automaton":
            # Allow setup and carry-over block before the sixth turn.
            return "beam" if turn >= 4 and turn % 6 in (4, 5, 0) else None
        hp, maximum = obs["monsters"][0, 0, 3:5]
        # Waiting one more turn can already trigger the cleanse via poison.
        poison = powers.get((1, "Poison"), 0)
        if maximum > 0 and hp - poison <= maximum * 0.68:
            return "execute"
        return None

    def decision(self, obs, prior, trials):
        why = self.window(obs, prior)
        if why is None:
            return None
        state, s = obs["scalars"][0], self.s
        which = np.flatnonzero(obs["mask"][0]).tolist()
        turn = int(state[s["turn"]])
        return {
            "boss": BOSSES[state[s["act_boss_id"]]],
            "reason": why,
            "turn": turn,
            "prior": int(prior),
            "moves": which,
            "names": [label(obs, a) for a in which],
            # The actual seed and the index of this game never enter this formula.
            "seeds": [9707533 + 7919 * turn + 104729 * k for k in range(trials)],
            "won": [[None] * trials for _ in which],
        }


def recommend(case, minimum=1, *, unique=False):
    """Switch only for a strict win gain in paired synthetic fights."""
    results = case["won"]
    if any(None in row for row in results):
        raise ValueError("Incomplete simulations")
    scores = list(map(sum, results))
    old = case["moves"].index(case["prior"])
    best = max(range(len(scores)), key=scores.__getitem__)
    gain = scores[best] - scores[old]
    if gain < minimum or (unique and scores.count(scores[best]) != 1):
        return case["prior"], gain
    return case["moves"][best], gain


def fit(cases, trials, *, threat=False):
    """Select a minimum simulated advantage per boss, then freeze for other seeds.

    Real outcomes are needed only for the best challenger. A stricter threshold
    either makes the identical one-step change or follows the paired control.
    """
    policy = {}
    for boss in ALL_BOSSES if threat else FLOORS:
        pairs = [c for c in cases if c["boss"] == boss and c["margin"] > 0]
        grid = []
        for cutoff in range(1, trials + 2):
            different = [c for c in pairs if c["margin"] >= cutoff]
            gain = sum(c["delta"] > 0 for c in different)
            loss = sum(c["delta"] < 0 for c in different)
            grid.append({"minimum": cutoff, "changes": len(different), "gain": gain, "loss": loss})
        # Require a positive result in training. Break ties in favour of fewer changes.
        best = max(grid, key=lambda x: (x["gain"] - x["loss"], -x["changes"], x["minimum"]))
        policy[boss] = {"minimum": best["minimum"], "grid": grid}
    return policy
