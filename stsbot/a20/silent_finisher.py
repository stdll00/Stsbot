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
