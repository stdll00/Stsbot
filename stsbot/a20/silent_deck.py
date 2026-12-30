"""Public A20H deck decisions for the Silent, independent of the combat actor."""

import json
from pathlib import Path

import numpy as np

from .silent_a0 import pick_reward
from .silent_assist import CURSES
from .silent_credit import RewardView
from .silent_draft import DAMAGE
from .silent_forecast import pick_card
from .silent_guide import POISON
from .tactics import CARDS, RELICS, SOURCE, VERB

DATA = Path(__file__).resolve().parents[2] / "experiments"
PROTECT = {
    "Apotheosis",
    "After Image",
    "Adrenaline",
    "Malaise",
    "Wraith Form v2",
    "Corpse Explosion",
    "Footwork",
    "Noxious Fumes",
    "Leg Sweep",
    "Catalyst",
    "Survivor",
    "Neutralize",
    "Acrobatics",
}
OUTLETS = {"Acrobatics", "Dagger Throw", "Calculated Gamble", "Tools of the Trade", "Prepared"}


def _replace(offer, prior, move, reason, **evidence):
    if move == prior:
        return None
    names = dict(zip(offer["choices"], offer["names"], strict=True))
    return {
        "prior": int(prior),
        "proposal": int(move),
        "reason": reason,
        "from": names[prior] or "SKIP",
        "to": names[move] or "SKIP",
        **evidence,
    }


def _poison(offer):
    return sum(offer["counts"].get(c, 0) for c in POISON) + int("TwistedFunnel" in offer["relics"])


def opening(offer, prior, values):
    """Apply the learned opening only when it does not break a supported combo."""
    if not offer or prior not in offer["choices"]:
        return None
    held = offer["counts"]
    old = offer["names"][offer["choices"].index(prior)]
    poison = _poison(offer)
    choice = prior
    unsupported = old == "Catalyst" and not poison
    if unsupported:
        # Score the remaining legal rewards, including passing, without letting
        # a speculative Catalyst compete with the first actual poison source.
        others = [i for i, name in enumerate(offer["names"]) if name != old]
        reduced = {
            k: [v[i] for i in others] if k in ("names", "up", "choices") else v
            for k, v in offer.items()
        }
        skip = reduced["choices"][reduced["names"].index("")]
        choice = pick_reward(reduced, skip)
        choice = pick_card(reduced, choice, values)
    elif old != "Acrobatics":
        choice = pick_card(offer, prior, values)
    if choice != prior:
        return _replace(
            offer,
            prior,
            choice,
            "needs_poison" if unsupported else "early_damage",
            poison_sources=poison,
            damage_sources=sum(held.get(c, 0) for c in DAMAGE),
        )
    # Survivor alone is too infrequent to plan around. Do not take the payoff
    # over another card or keep adding copies with no way to draw them.
    if not old and offer["act"] <= 2 and not ({"Underhanded Strike", "Eviscerate"} & held.keys()):
        outlets = sorted(OUTLETS.intersection(held))
        if outlets:
            for name in ("Underhanded Strike", "Eviscerate"):
                if name not in offer["names"]:
                    continue
                if name == "Eviscerate" and not ("Calculated Gamble" in held or len(outlets) >= 2):
                    continue
                spots = [i for i, n in enumerate(offer["names"]) if n == name]
                best = max(spots, key=offer["up"].__getitem__)
                return _replace(
                    offer, prior, offer["choices"][best], "discard_attack", outlets=outlets
                )
    return None


def boss(offer, prior, kind, table):
    """Use a conservative margin and protect the tools needed for the Heart."""
    choices, names = offer["choices"], offer["names"]
    if prior not in choices:
        return None
    old = names[choices.index(prior)] or "SKIP"
    if old not in table or (kind == "boss_card" and old in PROTECT):
        return None
    held, relics = offer["counts"], offer["relics"]

    def allowed(name):
        if name in ("", "SKIP") or name not in table or table[name]["offers"] < 20:
            return False
        if name == "Venomology" and "Sozu" in relics or name == "Sozu" and "Venomology" in held:
            return False
        if name == "Busted Crown":
            # Do not cut future options before we have both scaling and defense.
            return bool(
                {"Noxious Fumes", "Catalyst", "Accuracy"} & held.keys()
                and {"Footwork", "After Image", "Leg Sweep", "Wraith Form v2"} & held.keys()
            )
        if name == "Snecko Eye":
            heavy = (
                "Leg Sweep",
                "Dash",
                "Wraith Form v2",
                "Corpse Explosion",
                "Bouncing Flask",
                "Predator",
            )
            return sum(held.get(c, 0) for c in heavy) >= 3
        if name == "Velvet Choker":
            return not (
                {"Blade Dance", "Cloak And Dagger", "Infinite Blades", "Shuriken", "Kunai"}
                & (held.keys() | set(relics))
            )
        return True

    candidates = [i for i, n in enumerate(names) if allowed(n)]
    if not candidates:
        return None
    best = max(candidates, key=lambda i: table[names[i]]["value"])
    name = names[best]
    value = table[name]["value"]
    gain = value - table[old]["value"]
    margin = 0.03 if kind == "boss_card" else 0.055
    if value < 0.015 or gain < margin:
        return None
    return _replace(
        offer, prior, choices[best], kind, gain=round(gain, 6), offers=table[name]["offers"]
    )


class SilentDeck:
    def __init__(self, schema):
        self.view = RewardView(schema)
        self.s = self.view.s
        self.relic = schema.code("decision_kind", "BOSS_RELIC")
        self.edit = schema.code("decision_kind", "DECK_SELECT")
        self.purpose = schema.enums["select_purpose"]
        self.kinds = (self.view.reward, self.relic, self.edit)
        self.values = json.loads((DATA / "silent-forecast/draft.json").read_bytes())["values"]
        self.table = json.loads((DATA / "silent-deck/boss.json").read_bytes())

    def review(self, obs, prior):
        state, s = obs["scalars"], self.s
        kind = state[s["decision_kind"]]
        if (
            kind not in self.kinds
            or state[s["ascension"]] != 20
            or not state[s["final_act"]]
            or state[s["obs_overflow"]]
            or not 0 <= prior < len(obs["mask"])
            or not obs["mask"][prior]
        ):
            return None
        batch = {k: v[None] for k, v in obs.items()}
        if kind == self.view.reward:
            offer = self.view.describe(batch, 0)
            if not offer:
                return None
            if offer["floor"] == 16:
                return boss(offer, prior, "boss_card", self.table["boss_card"])
            if offer["floor"] < 33:
                return opening(offer, prior, self.values)
            return None

        deck = self.view.deck.describe(batch, 0)
        if sum(deck["counts"].values()) != state[s["deck_size"]]:
            return None
        if kind == self.relic and state[s["floor"]] == 17:
            actions = [int(a) for a in np.flatnonzero(obs["mask"]) if VERB[a] == "CHOOSE_OPTION"]
            names = [RELICS[obs["options"][SOURCE[a], 1]] for a in actions]
            return boss(
                dict(deck, choices=actions, names=names),
                prior,
                "boss_relic",
                self.table["boss_relic"],
            )
        if kind != self.edit or VERB[prior] != "SELECT_CARD":
            return None
        purpose = self.purpose[state[s["select_purpose"]]]
        if purpose not in ("UPGRADE", "REMOVE", "TRANSFORM"):
            return None
        ids = [int(a) for a in np.flatnonzero(obs["mask"]) if VERB[a] == "SELECT_CARD"]
        names = [CARDS[obs["cards"][SOURCE[a], 0]] for a in ids]
        old = names[ids.index(prior)]
        offer = dict(deck, choices=ids, names=names)
        if purpose == "UPGRADE":
            if (
                "Catalyst" in names
                and _poison(offer) >= 2
                and old not in ("Apotheosis", "Wraith Form v2", "Footwork", "Noxious Fumes")
            ):
                return _replace(
                    offer,
                    prior,
                    ids[names.index("Catalyst")],
                    "upgrade_poison",
                    poison_sources=_poison(offer),
                )
        elif old in PROTECT:
            for name in (*CURSES, "Strike_G", "Defend_G", "Slice", "Quick Slash", "Flying Knee"):
                if name in names and (purpose == "REMOVE" or name not in CURSES):
                    return _replace(
                        offer, prior, ids[names.index(name)], "protect_core", purpose=purpose
                    )
        return None
