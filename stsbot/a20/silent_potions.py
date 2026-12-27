"""Keep scaling potions for elites and bosses in low-risk Silent hallway fights."""

import numpy as np
from sts_env import layout, vocab_names

from .tactics import CARDS, LAYOUT, SOURCE, VERB

POTIONS = ("", *vocab_names()["potion"])
RESERVE = {
    POTIONS.index(name)
    for name in ("CultistPotion", "Dexterity Potion", "PowerPotion", "Strength Potion")
}


class SilentPotions:
    def __init__(self, schema):
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.hall = schema.code("room_symbol", "MONSTER")
        self.potion = schema.col("potions", "potion_id")
        self.block = schema.col("cards", "block")
        self.cost = schema.col("cards", "cost_for_turn")

    def choose(self, obs, prior):
        if VERB[prior] != "USE_POTION":
            return prior
        st, s = obs["scalars"], self.s
        if (
            st[s["decision_kind"]] != self.combat
            or st[s["room_kind"]] != self.hall
            or st[s["act"]] not in (2, 3)
            or st[s["runic_dome"]]
            or st[s["obs_overflow"]]
            or obs["potions"][SOURCE[prior], self.potion] not in RESERVE
        ):
            return prior
        risk = int(st[s["incoming_max"]]) - int(st[s["block"]])
        hp = int(st[s["hp"]])
        if risk > 12 or risk >= hp or 2 * hp < st[s["max_hp"]]:
            return prior
        if np.count_nonzero(obs["potions"][:, self.potion]) >= st[s["potion_slots"]]:
            return prior

        mask = obs["mask"]
        start = s["free_kill_plays_0"]
        if st[start : start + 3].any():
            kills = layout.free_kill_mask(st[start : start + 3]) & (mask != 0)
            if kills.any():
                return int(kills.argmax())
        # Play an efficient card first. Do not force a discard, exhaust or
        # expensive setup move just to avoid drinking a potion.
        best, value = prior, 0
        legal = np.flatnonzero(mask)
        plays = legal[VERB[legal] == "PLAY"]
        if not len(plays) and risk <= 6:
            end = legal[VERB[legal] == "END_TURN"]
            if len(end):
                return int(end[0])
        for move in plays:
            source = SOURCE[move]
            card = obs["cards"][source]
            cost = int(card[self.cost])
            if cost not in (0, 1):
                continue
            name = CARDS[card[0]]
            if name in ("Neutralize", "Adrenaline"):
                return int(move)
            if name in ("Defend_G", "Backflip"):
                score = 2 * min(risk, int(card[self.block]))
            elif name in ("Strike_G", "Poisoned Stab", "Shiv", "Slice", "Endless Agony"):
                target = LAYOUT["tgt_row"][move]
                score = int(obs["hand_dmg"][source, target]) + 4 * (cost == 0)
            else:
                continue
            if score > value:
                best, value = int(move), score
        return best
