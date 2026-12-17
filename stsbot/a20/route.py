"""Spend resources and choose public event outcomes to preserve a full run."""

import numpy as np
from sts_env import vocab_names

from .tactics import CARDS, MARK_OF_THE_BLOOM, RELICS, SOURCE, VERB

EVENTS = ("", *vocab_names()["event"])
NEOW = ("", *vocab_names()["neow_type"])
COST = ("", *vocab_names()["neow_drawback"])
# Original option slots, not ranks in the list of currently affordable choices.
# Take free improvements and avoid spending HP on unnecessary fights.
EVENT_PICKS = {
    "Accursed Blacksmith": 0,
    "Golden Shrine": 0,
    "Golden Wing": 1,
    "Purifier": 0,
    "Upgrade Shrine": 0,
    "Masked Bandits": 0,
    "Nest": 0,
    "WeMeetAgain": 0,
    "Living Wall": 2,
    "Duplicator": 0,
    "Drug Dealer": 2,  # Mutagenic Strength, without adding J.A.X. to the deck.
    "Colosseum": 0,  # Return to the map after the compulsory fight.
    "Cursed Tome": 1,
    "The Woman in Blue": 1,
    "Addict": 0,
    "Back to Basics": 1,
    "Transmorgrifier": 0,
    "Beggar": 0,
    "Designer": 0,
}


BLESSING = {
    "THREE_RARE_CARDS": 9,
    "THREE_CARDS": 5,
    "RANDOM_COLORLESS_2": 4,
    "THREE_ENEMY_KILL": 6,
    "RANDOM_COMMON_RELIC": 6,
    "TEN_PERCENT_HP_BONUS": 5,
    "HUNDRED_GOLD": 5,
    "TWENTY_PERCENT_HP_BONUS": 6,
    "TWO_FIFTY_GOLD": 7,
    "TRANSFORM_TWO_CARDS": 6,
    "ONE_RARE_RELIC": 8,
    "ONE_RANDOM_RARE_CARD": 4,
    "UPGRADE_CARD": 3,
}
DRAWBACK = {"CURSE": 6, "PERCENT_DAMAGE": 3, "TEN_PERCENT_HP_LOSS": 2, "NO_GOLD": 2}

SHOP_RELICS = (
    "Membership Card",
    "FossilizedHelix",
    "Torii",
    "Pantograph",
    "Incense Burner",
    "HornCleat",
    "Anchor",
    "Vajra",
    "Oddly Smooth Stone",
    "DataDisk",
    "Orichalcum",
    "Mummified Hand",
    "Kunai",
    "Shuriken",
    "Thread and Needle",
    "Bag of Preparation",
)


def _event(name, choices, hp, full, gold):
    if name == "Big Fish":
        # Banana for healing, doughnut for max HP. The box also adds Regret.
        return 0 if full - hp > 10 else 1
    if name == "The Cleric":
        return 0 if full - hp >= 8 else 1
    if name == "Mushrooms":
        return 1 if hp < 20 else 0
    if name == "The Library":
        return 1 if full - hp > 8 else 0
    if name == "Forgotten Altar":
        if any(SOURCE[a] == 0 for a in choices):
            return 0
        return 1 if hp > 40 else 2
    if name == "The Woman in Blue" and gold < 30:
        return 0
    return EVENT_PICKS.get(name)


def _path(rules, paths, choices, state, action):
    s = rules.s
    act, gold = state[s["act"]], state[s["gold"]]
    # Keep the burning elite reachable, even if it is the riskiest path.
    if act == 3 and not state[s["emerald_key"]]:
        valid = [
            a for a in choices if paths[SOURCE[a] + 1, rules.schema.col("paths", "green_key")] == 1
        ]
        if valid:
            choices = valid
        else:
            return action
    if len(choices) == 1:
        return choices[0]

    def rank(a):
        path = paths[SOURCE[a] + 1]

        def v(k):
            return int(path[rules.schema.col("paths", k)])

        room = rules.schema.enums["room_symbol"][v("symbol")]
        now = {
            "ELITE": -10,
            "EMERALD": -10,
            "SHOP": 5 if gold >= 100 else 0,
            "REST": 7,
            "EVENT": 3 if act >= 2 else 1,
            "MONSTER": 3 if act == 1 and state[s["floor"]] < 5 else 0,
        }.get(room, 0)
        return (
            now
            + 3 * v("end_rest_max")
            - 9 * v("end_elite_min")
            - (2 if act >= 2 else 0.1) * v("end_monster_min")
        )

    return max(choices, key=rank)


def adjust(rules, obs, i, kind, state, action):
    """Apply survival priorities after drafting. Use the original legal fallback."""
    if kind == "CARD_REWARD" and state[rules.s["floor"]] == 16 and VERB[action] == "SKIP":
        # The first boss chest still belongs to Act 1. Fill gaps in the
        # early draft before the Act 2 policy takes over.
        priorities = {
            "watcher": ("SpiritShield", "DevaForm", "Wish", "LessonLearned", "Brilliance"),
            "silent": ("Wraith Form v2", "Burst"),
        }.get(rules.character, ())
        offers = {
            CARDS[obs["cards"][i, SOURCE[b], 0]]: b
            for b in np.flatnonzero(obs["mask"][i])
            if VERB[b] == "SELECT_CARD"
        }
        return next((offers[k] for k in priorities if k in offers), action)
    if kind == "CARD_REWARD" and rules.character == "defect" and state[rules.s["act"]] == 4:
        # Dark can store damage between Heart attacks. Multi-Cast can
        # release it repeatedly without needing more copies of the orb.
        rows = obs["cards"][i]
        deck = {CARDS[c] for c in rows[rows[:, 1] == rules.schema.code("loc", "DECK"), 0]}
        if "Multi-Cast" not in deck and deck.intersection(
            {"Doom and Gloom", "Darkness", "Rainbow"}
        ):
            for a in np.flatnonzero(obs["mask"][i]):
                if VERB[a] == "SELECT_CARD" and CARDS[rows[SOURCE[a], 0]] == "Multi-Cast":
                    return a
    if kind not in ("MAP", "NEOW", "EVENT", "CAMPFIRE", "SHOP"):
        return action
    choices = [a for a in np.flatnonzero(obs["mask"][i]) if VERB[a] == "CHOOSE_OPTION"]
    if not choices:
        return action
    if kind == "MAP":
        return _path(rules, obs["paths"][i], choices, state, action)
    rows = obs["options"][i]
    s = rules.s
    if kind == "NEOW":
        if rules.character == "watcher":
            return action  # Keep the Watcher stance strategy's boss swap.

        # The first option parameter is the displayed drawback, including
        # curses and direct HP loss. Do not assume every rare offer is safe.
        def priority(a):
            row = rows[SOURCE[a]]
            return BLESSING.get(NEOW[row[1]], 0) - DRAWBACK.get(COST[row[2]], 0)

        return max(choices, key=priority)
    if kind == "SHOP":
        relic = rules.schema.code("option_kind", "SHOP_RELIC")
        items = {RELICS[rows[SOURCE[a], 1]]: a for a in choices if rows[SOURCE[a], 0] == relic}
        return next((items[k] for k in SHOP_RELICS if k in items), action)

    hp, full = int(state[s["hp"]]), int(state[s["max_hp"]])
    if kind == "EVENT":
        name = EVENTS[state[s["event_id"]]]
        pick = _event(name, choices, hp, full, state[s["gold"]])
        return next((a for a in choices if SOURCE[a] == pick), action)

    # Keep the last Act 3 fire for Recall. Before bosses even a partial
    # heal can be worth more than an extra upgrade.
    act, floor = state[s["act"]], state[s["floor"]]
    if MARK_OF_THE_BLOOM in obs["relics"][i, :, 0]:
        # Rest remains legal even when this relic prevents all healing.
        options = {rules.camp[rows[SOURCE[a], 1]]: a for a in choices}
        order = ("RecallOption", "SmithOption", "DigOption", "LiftOption", "TokeOption")
        return next((options[k] for k in order if k in options), action)
    if act == 3 and not state[s["ruby_key"]] and floor >= 47:
        return action
    pre_boss = floor in (15, 32, 49) or act == 4
    need = full - hp >= (12 if pre_boss else int(0.28 * full))
    want = "RestOption" if need else "SmithOption"
    return next((a for a in choices if rules.camp[rows[SOURCE[a], 1]] == want), action)
