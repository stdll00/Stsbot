"""Optional Silent interventions on public decisions before the Act 3 bosses."""

from pathlib import Path

import numpy as np

from .route import EVENTS
from .tactics import CARDS, SOURCE, VERB

# Prefer immediate damage and limits on long turns. Parasite costs max HP to remove.
CURSES = (
    "Pain",
    "Normality",
    "Regret",
    "Shame",
    "Doubt",
    "Decay",
    "Writhe",
    "Injury",
    "Clumsy",
    "Parasite",
)
SEVERE = CURSES[:3]
IRON_EVENTS = ("Big Fish", "Golden Shrine", "Purifier", "The Mausoleum")
IRON = Path("models/a20/transfer.npz")


class IronAdvice:
    """Reuse the Ironclad encoder and head together, without relabelling checkpoints."""

    def __init__(self, root=Path("runs/a20/teacher")):
        from .backbone import Backbone
        from .teacher import prepare
        from .transfer import PolicyHead

        prepare(root)
        self.encode = Backbone(root)
        self.head = PolicyHead.load(IRON)

    def __call__(self, obs, kind):
        ids, context, moves = self.encode(obs)
        if not np.array_equal(ids, np.flatnonzero(obs["mask"])):
            raise ValueError("Ironclad encoder disagrees with Silent legal moves")
        return self.head.pick(kind, context, moves, ids)


class SilentAssist:
    def __init__(self, schema, iron=None):
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.shop, self.event, self.select = (
            schema.code("decision_kind", k) for k in ("SHOP", "EVENT", "DECK_SELECT")
        )
        self.remove = schema.code("select_purpose", "REMOVE")
        self.purge = schema.code("option_kind", "SHOP_PURGE")
        self.deck = schema.code("loc", "DECK")
        self.iron = iron

    def eligible(self, obs):
        state = obs["scalars"]
        s = self.s
        kind = state[:, s["decision_kind"]]
        return (state[:, s["floor"]] < 50) & (
            (kind == self.shop)
            | (kind == self.event)
            | ((kind == self.select) & (state[:, s["select_purpose"]] == self.remove))
        )

    def choose(self, obs, move, arm):
        """Return the action and a short description for auditing the first change."""
        state, s = obs["scalars"], self.s
        kind = state[s["decision_kind"]]
        if state[s["floor"]] >= 50:
            return move, ""
        if kind == self.select and state[s["select_purpose"]] == self.remove:
            if arm in ("avoid", "fish", "iron-events"):
                return move, ""
            if VERB[move] != "SELECT_CARD" or state[s["select_picked"]]:
                return move, ""
            if arm == "iron-remove":
                return self.iron(obs, kind), "iron-remove"
            cards = obs["cards"]
            legal = np.flatnonzero(obs["mask"])
            offers = {CARDS[cards[SOURCE[a], 0]]: int(a) for a in legal if VERB[a] == "SELECT_CARD"}
            for name in CURSES:
                if name in offers:
                    return offers[name], "remove/" + name
            if arm in ("strike", "free"):
                for a in legal:
                    if VERB[a] == "SELECT_CARD":
                        card = cards[SOURCE[a]]
                        if CARDS[card[0]] == "Strike_G" and not card[4]:
                            return int(a), "strike"
        elif kind == self.shop and arm in ("shop", "severe", "combined"):
            cards = obs["cards"]
            held = {CARDS[c[0]] for c in cards if c[1] == self.deck}
            for name in CURSES if arm == "shop" else SEVERE:
                if name in held:
                    for a in np.flatnonzero(obs["mask"]):
                        if (
                            VERB[a] == "CHOOSE_OPTION"
                            and obs["options"][SOURCE[a], 0] == self.purge
                        ):
                            return int(a), "shop/" + name
                    break
        elif kind == self.event:
            event = EVENTS[state[s["event_id"]]]
            if event not in IRON_EVENTS:
                return move, ""
            slots = {
                int(SOURCE[a]): int(a)
                for a in np.flatnonzero(obs["mask"])
                if VERB[a] == "CHOOSE_OPTION"
            }
            if len(slots) < 2:
                return move, ""
            if arm == "iron-events":
                return self.iron(obs, kind), event
            if arm == "free" and event == "Purifier":
                return slots.get(0, move), event
            if arm in ("avoid", "fish", "combined"):
                if event == "Big Fish":
                    slot = 0 if state[s["max_hp"]] - state[s["hp"]] > 10 else 1
                    return slots.get(slot, move), event
                if arm != "fish" and event in ("Golden Shrine", "The Mausoleum"):
                    return slots.get(int(event == "The Mausoleum"), move), event
        return move, ""
