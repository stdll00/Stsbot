"""Opt-in final boss tactics for the Silent using only a public observation."""

import numpy as np
from sts_env import vocab_names

from .silent_lethal import HITS, POWER, TARGET
from .tactics import CARDS, SOURCE, VERB

MONSTER = ("", *vocab_names()["monster"])
DIRECT = frozenset(
    (
        "Shiv",
        "Strike_G",
        "Slice",
        "Glass Knife",
        "Backstab",
        "Dash",
        "Flying Knee",
        "Predator",
        "Dagger Throw",
        "Eviscerate",
        "Riddle With Holes",
    )
)
SETUP = frozenset(
    (
        "Blade Dance",
        "Acrobatics",
        "Burst",
        "Calculated Gamble",
        "Prepared",
        "Concentrate",
        "Expertise",
        "Adrenaline",
    )
)


class SilentFinisher:
    def __init__(self, schema):
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.block = schema.col("cards", "block")
        self.magic = schema.col("cards", "magic")

    def choose(self, obs, prior):
        st, s = obs["scalars"], self.s
        kill = s["free_kill_plays_0"]
        if (
            st[s["floor"]] != 50
            or st[s["decision_kind"]] != self.combat
            or st[s["runic_dome"]]
            or st[s["obs_overflow"]]
            or VERB[prior] != "PLAY"
            or st[kill : kill + 3].any()
        ):
            return prior
        monsters = obs["monsters"]
        names = [MONSTER[m] for m in monsters[:, 0]]
        card = CARDS[obs["cards"][SOURCE[prior], 0]]
        # Cultists gain strength each turn. Keep debuffs on the policy's chosen target.
        if card in DIRECT and TARGET[prior] >= 0 and names[TARGET[prior]] == "AwakenedOne":
            options = [
                a
                for a in np.flatnonzero(obs["mask"])
                if VERB[a] == "PLAY"
                and SOURCE[a] == SOURCE[prior]
                and TARGET[a] >= 0
                and names[TARGET[a]] == "Cultist"
            ]
            if options:
                return int(
                    min(options, key=lambda a: monsters[TARGET[a], 3] + monsters[TARGET[a], 5])
                )
        if "TimeEater" not in names or (card not in DIRECT and card not in SETUP):
            return prior
        boss = names.index("TimeEater")
        powers = {(i, POWER[p]): n for i, p, n in obs["powers"][:, :3] if p}
        if powers.get((boss + 1, "Time Warp")) != 11:
            return prior
        # Preserve direct finishes including poison ticking through block.
        poison = powers.get((boss + 1, "Poison"), 0)
        hit = max(0, int(obs["hand_dmg"][SOURCE[prior], boss]))
        dealt = max(0, hit * HITS.get(card, 1) - int(monsters[boss, 5]))
        if poison + dealt >= monsters[boss, 3]:
            return prior
        # The next play ends the turn immediately. Draw and generated Shivs
        # cannot be spent. Estimate incoming with Time Warp's extra strength.
        hits = int(monsters[boss, 8])
        gap = max(0, int(st[s["incoming_max"]]) + 2 * hits - int(st[s["block"]]))
        if (0, "IntangiblePlayer") in powers:
            gap = max(0, hits - int(st[s["block"]]))

        def score(a):
            src = SOURCE[a]
            row = obs["cards"][src]
            name = CARDS[row[0]]
            block = max(0, int(row[self.block]))
            if name == "PiercingWail" and (boss + 1, "Artifact") not in powers:
                block += hits * int(row[self.magic])
            if name == "Wraith Form v2":
                block = max(0, gap - hits)
            damage = max(0, int(obs["hand_dmg"][src, boss])) * HITS.get(name, 1)
            return min(block, gap), damage

        plays = (a for a in np.flatnonzero(obs["mask"]) if VERB[a] == "PLAY")
        best = max(plays, key=score)
        return int(best) if score(best) > score(prior) else prior


class TimeWarp:
    """Value the last card before Time Warp ends the turn.

    The score is a combat heuristic. It does not certify a win or replace
    an existing engine-certified kill.
    """

    def __init__(self, schema, *, ascension=0):
        self.ascension = ascension
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.block = schema.col("cards", "block")
        self.magic = schema.col("cards", "magic")
        self.upgrade = schema.col("cards", "upgrades")
        self.cost = schema.col("cards", "cost_for_turn")
        self.hits = schema.col("monsters", "intent_hits")
        self.hp = schema.col("monsters", "hp")
        self.armor = schema.col("monsters", "block")

    def choose(self, obs, prior):
        state, s = obs["scalars"], self.s
        start = s["free_kill_plays_0"]
        if (
            state[s["floor"]] != 50
            or state[s["decision_kind"]] != self.combat
            or state[s["ascension"]] != self.ascension
            or state[s["runic_dome"]]
            or state[s["obs_overflow"]]
            or state[start : start + 3].any()
            or VERB[prior] not in ("PLAY", "END_TURN")
        ):
            return prior
        enemy = obs["monsters"][0]
        if MONSTER[enemy[0]] != "TimeEater" or enemy[self.hp] <= 0:
            return prior
        effects = {POWER[p]: int(n) for owner, p, n in obs["powers"][:, :3] if owner == 1 and p}
        clock = effects.get("Time Warp", 0)
        poison = effects.get("Poison", 0)
        health = int(enemy[self.hp])
        if clock not in (10, 11) or poison >= health:
            return prior
        cards = obs["cards"]
        energy = int(state[s["energy"]])
        hits = max(0, int(enemy[self.hits]))
        # Time Warp adds Strength before the enemy attacks.
        danger = max(0, int(state[s["incoming_max"]]) + 2 * hits - int(state[s["block"]]))

        def name(move):
            return CARDS[cards[SOURCE[move], 0]]

        def damage(move):
            return max(0, int(obs["hand_dmg"][SOURCE[move], 0])) * HITS.get(name(move), 1)

        plays = [int(m) for m in np.flatnonzero(obs["mask"]) if VERB[m] == "PLAY"]
        if VERB[prior] == "END_TURN":
            # Reset now if we can fill the last slots without consuming a
            # limited defensive resource or deliberately taking a fatal hit.
            if danger >= state[s["hp"]]:
                return prior
            options = [
                m
                for m in plays
                if name(m)
                not in ("Wraith Form v2", "PiercingWail", "Catalyst", "Malaise", "Apparition")
            ]
            if clock == 10:

                def cost(move):
                    return max(0, int(cards[SOURCE[move], self.cost]))

                options = [
                    m
                    for m in options
                    if any(SOURCE[n] != SOURCE[m] and cost(m) + cost(n) <= energy for n in options)
                ]
            return max(
                options,
                key=lambda m: damage(m) + max(0, int(cards[SOURCE[m], self.block])),
                default=prior,
            )

        if clock != 11 or damage(prior) + poison >= health + int(enemy[self.armor]):
            return prior

        def value(move):
            row = cards[SOURCE[move]]
            card = name(move)
            block = max(0, int(row[self.block]))
            hit = damage(move)
            if card == "PiercingWail" and "Artifact" not in effects:
                block += hits * int(row[self.magic])
            if card == "Wraith Form v2":
                block += danger
            if card == "Malaise" and "Artifact" not in effects:
                block += energy * hits + 0.25 * int(state[s["incoming_max"]])
            if "Artifact" not in effects:
                if card == "Catalyst":
                    hit += poison * (1 + int(row[self.upgrade] > 0))
                if card in ("Poisoned Stab", "Deadly Poison", "Crippling Poison"):
                    hit += 2 * int(row[self.magic])
            if card in ("Noxious Fumes", "Footwork", "After Image", "Caltrops"):
                hit += 14
            return 2.5 * min(danger, block) + hit + 1.5 * (move == prior)

        return max(plays, key=value, default=prior)
