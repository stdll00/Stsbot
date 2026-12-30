"""Select moments for a Silent reviewer using only the current public screen."""

from .copilot_view import NAMES
from .tactics import CARDS, SOURCE, VERB

POISON = {
    "Deadly Poison",
    "Bouncing Flask",
    "Poisoned Stab",
    "Noxious Fumes",
    "Crippling Poison",
    "Corpse Explosion",
    "Envenom",
}

# Prefer handoffs where the right pick depends on a multi-floor plan.
BUILD = {"Wraith Form v2", "After Image", "Catalyst", "Burst", "Night Terror"}
SUPPORT = {
    "Footwork",
    "Noxious Fumes",
    "Well Laid Plans",
    "Leg Sweep",
    "Malaise",
    "Bouncing Flask",
    "Corpse Explosion",
    "Accuracy",
    "PiercingWail",
    "Calculated Gamble",
}
EVENTS = {"Ghosts", "MindBloom", "Vampires", "Falling", "Duplicator", "Forgotten Altar"}


class Gate:
    def __init__(self, schema, *, strategy=False):
        self.strategy = strategy
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.enums = schema.enums
        self.path = {c.name: c.offset for c in schema["paths"].columns}

    def reason(self, obs, proposal, scores, reviews):
        """Return a stable reason code or None. Scores are policy weights, not win rates."""
        if len(scores) < 2:
            return None
        st, s = obs["scalars"], self.s
        floor, turn = st[s["floor"]], st[s["turn"]]
        kind = self.enums["decision_kind"][st[s["decision_kind"]]]
        room = self.enums["room_symbol"][st[s["room_kind"]]]
        here = [r for r in reviews if r["floor"] == floor]
        combat = kind in ("COMBAT_TURN", "HAND_SELECT", "GRID_SELECT", "CARD_CHOICE")
        if st[s["obs_overflow"]]:
            return "observation_limit"
        top, second = sorted(scores.values(), reverse=True)[:2]
        close = top - second < 0.15
        hp = int(st[s["hp"]])
        if combat:
            prior = {r["reason"] for r in here if r["turn"] == turn}
            danger = 0 if st[s["runic_dome"]] else int(st[s["incoming_max"]]) - int(st[s["block"]])
            # A redraw or an earlier review must not hide a newly fatal turn.
            if kind == "COMBAT_TURN" and danger >= hp and "lethal_threat" not in prior:
                return "lethal_threat"
            if VERB[proposal] == "USE_POTION" and (self.strategy or "scarce_potion" not in prior):
                potion = NAMES["potion"][obs["potions"][SOURCE[proposal], 1]]
                if potion in ("DuplicationPotion", "GhostInAJar", "SmokeBomb"):
                    return "scarce_potion"
            # A duplicated discard can throw away the very skill the
            # reviewer set up. Allow one intervention before the plan breaks.
            if (
                kind == "HAND_SELECT"
                and self.enums["select_purpose"][st[s["select_purpose"]]] == "DISCARD"
                and "combo_discard" not in prior
                and VERB[proposal] == "SELECT_CARD"
                and CARDS[obs["cards"][SOURCE[proposal], 0]]
                in {"Blade Dance", "Catalyst", "Deadly Poison", "Calculated Gamble"}
                and any(
                    owner == 0 and NAMES["power"][p] == "Burst" and amount > 0
                    for owner, p, amount in obs["powers"][:, :3]
                )
            ):
                return "combo_discard"
            # A discard can make Sneaky Strike energy-neutral. Spending the last
            # two energy first silently loses that attack, even after an earlier review.
            if (
                self.strategy
                and kind == "COMBAT_TURN"
                and st[s["discarded_this_turn"]]
                and "discard_refund" not in prior
                and VERB[proposal] in ("PLAY", "END_TURN")
            ):
                energy = int(st[s["energy"]])
                cost = energy if VERB[proposal] == "END_TURN" else obs["cards"][SOURCE[proposal], 6]
                remaining = energy - cost if cost >= 0 else 0
                if any(
                    VERB[a] == "PLAY"
                    and CARDS[obs["cards"][SOURCE[a], 0]] == "Underhanded Strike"
                    and remaining < obs["cards"][SOURCE[a], 6] <= 2
                    for a in scores
                ) and (
                    VERB[proposal] != "PLAY"
                    or CARDS[obs["cards"][SOURCE[proposal], 0]] != "Underhanded Strike"
                ):
                    return "discard_refund"
            if prior:
                return None
            if st[s["act"]] == 4 and turn == 1:
                return "act4_opening"
            if kind != "COMBAT_TURN":
                return None
            if danger >= 20 and (room in ("ELITE", "BOSS") or 2 * danger >= hp):
                return "heavy_attack"
            if room in ("BOSS", "ELITE"):
                powers = {}
                for owner, power, amount in obs["powers"][:, :3]:
                    if owner and power:
                        name = NAMES["power"][power]
                        powers[name] = max(int(amount), powers.get(name, 0))
                playable = {CARDS[obs["cards"][SOURCE[a], 0]] for a in scores if VERB[a] == "PLAY"}
                if "Catalyst" in playable and (
                    "Burst" in playable or powers.get("Poison", 0) >= 10
                ):
                    return "poison_timing"
                if (
                    st[s["act"]] == 4
                    and "Calculated Gamble" in playable
                    and st[s["hand_size"]] >= 8
                ):
                    return "redraw"
                if powers.get("Time Warp", 0) >= 9 and playable:
                    return "time_warp"
            return None

        # Do not stop at a lone proceed button just because a potion can be discarded.
        options = [a for a in scores if VERB[a] not in ("DISCARD_POTION", "USE_POTION")]
        if len(options) < 2:
            return None
        if kind in ("NEOW", "BOSS_RELIC"):
            return kind.lower()
        if kind == "MAP" and VERB[proposal] == "CHOOSE_OPTION":
            # A camp can be the last fork before a forced elite. Check the
            # minimum count on each remaining path as well as the next room.
            routes = {a: obs["paths"][SOURCE[a] + 1] for a in options if VERB[a] == "CHOOSE_OPTION"}
            elite = self.path["end_elite_min"]
            rooms = {
                a: self.enums["room_symbol"][path[self.path["symbol"]]]
                for a, path in routes.items()
            }
            risky = {"ELITE", "EMERALD"}
            early_or_low = (st[s["act"]] == 1 and floor < 9) or 3 * hp <= st[s["max_hp"]]
            if (
                early_or_low
                and rooms[proposal] in risky
                and any(room not in risky for room in rooms.values())
            ) or (
                3 * hp <= st[s["max_hp"]]
                and routes[proposal][elite] > min(p[elite] for p in routes.values())
            ):
                return "elite_route"
        if kind == "CARD_REWARD":
            if room == "BOSS":
                return "boss_card"
            offer = {CARDS[obs["cards"][SOURCE[a], 0]] for a in options if VERB[a] == "SELECT_CARD"}
            if BUILD & offer:
                return "build_card"
            if POISON & offer:
                deck = {CARDS[c[0]] for c in obs["cards"] if self.enums["loc"][c[1]] == "DECK"}
                if "Catalyst" in deck and not POISON & deck:
                    return "first_poison"
            if SUPPORT & offer and (close or scores[proposal] < top):
                return "contested_card"
        if kind == "DECK_SELECT":
            purpose = self.enums["select_purpose"][st[s["select_purpose"]]]
            # This event uses the generic CHOOSE purpose for its second screen.
            if (
                self.strategy
                and purpose == "CHOOSE"
                and room == "EVENT"
                and NAMES["event"][st[s["event_id"]]] == "Duplicator"
            ):
                return "card_duplicate"
            if purpose in ("BOTTLE", "DUPLICATE"):
                return "card_" + purpose.lower()
            # Neow transforms have purpose CHOOSE rather than TRANSFORM.
            losing_card = purpose in ("REMOVE", "TRANSFORM") or (floor == 0 and purpose == "CHOOSE")
            if losing_card and VERB[proposal] == "SELECT_CARD":
                target = CARDS[obs["cards"][SOURCE[proposal], 0]]
                if target in BUILD | SUPPORT | {"Neutralize", "Survivor"}:
                    return "protect_card"
            if purpose == "UPGRADE" and any(
                VERB[a] == "SELECT_CARD" and CARDS[obs["cards"][SOURCE[a], 0]] in BUILD
                for a in options
            ):
                return "build_upgrade"
        if kind == "CAMPFIRE" and 2 * hp <= st[s["max_hp"]] and close:
            return "rest_or_upgrade"
        if kind == "SHOP" and (st[s["gold"]] >= 120 or st[s["act"]] == 4):
            # SHOP -> CONFIRM at the entrance has no inventory yet.
            inventory = any(
                VERB[a] == "SELECT_CARD"
                or (
                    VERB[a] == "CHOOSE_OPTION"
                    and self.enums["option_kind"][obs["options"][SOURCE[a], 0]].startswith("SHOP_")
                )
                for a in options
            )
            if inventory and not any(r["reason"] == "shop" for r in here):
                return "shop"
        if (
            kind == "EVENT"
            and NAMES["event"][st[s["event_id"]]] in EVENTS
            and not any(r["reason"] == "event" for r in here)
        ):
            return "event"
        return None
