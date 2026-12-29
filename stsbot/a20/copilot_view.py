"""Compact decision brief from a single public observation. No episode or future state."""

from collections import Counter

import numpy as np
from sts_env import vocab_names

from .student import LAYOUT
from .tactics import SOURCE, VERB

NAMES = {kind: ("", *names) for kind, names in vocab_names().items()}


def _card(row):
    return NAMES["card"][row[0]] + "+" * int(row[4])


def _option(obs, schema, i):
    row = obs["options"][i]
    kind = schema.enums["option_kind"][row[0]]
    key, arg, p1, p2 = row[1:5]
    if kind == "MAP":
        # Path row zero is the current room, not the first exit.
        p = obs["paths"][i + 1]
        return (
            f"{schema.enums['room_symbol'][p2]} x={arg} green={p[19]} "
            f"fights={p[4]}-{p[5]} elites={p[6]}-{p[7]} rests={p[8]}-{p[9]} "
            f"shops={p[10]}-{p[11]} nextShop/Rest/Elite={p[22]}/{p[23]}/{p[24]}"
        )
    if kind == "EVENT":
        # The original event index can have gaps when a choice is unavailable.
        entity = schema.enums["option_entity"][row[6]].lower()
        name = "" if entity == "none" else " " + NAMES[entity][row[7]]
        if entity == "card" and row[8]:
            name += "+"
        return f"{NAMES['event'][key]} choice={arg} params={p1},{p2},{row[5]}{name}"
    if kind == "NEOW":
        if not key:
            return "NEOW proceed"
        return f"NEOW {NAMES['neow_type'][key]} / {NAMES['neow_drawback'][arg]}"
    if kind == "REWARD":
        reward = NAMES["reward_type"][key]
        if reward == "RELIC":
            return f"RELIC {NAMES['relic'][p1]}"
        if reward == "POTION":
            return f"POTION {NAMES['potion'][p2]}"
        return f"{reward} {arg}G" if reward in ("GOLD", "STOLEN_GOLD") else reward
    if kind == "BOSS_RELIC":
        return f"BOSS_RELIC {NAMES['relic'][key]}"
    if kind == "CAMPFIRE":
        name = NAMES["campfire_option"][key]
        return f"{name} {arg}HP" if name == "RestOption" else name
    if kind in ("SHOP_RELIC", "SHOP_POTION"):
        item = NAMES["relic" if kind == "SHOP_RELIC" else "potion"][key]
        return f"BUY {item} {arg}G"
    if kind == "SHOP_PURGE":
        return f"SHOP_PURGE {arg}G"
    if kind == "MATCH_SLOT":
        item = NAMES["card"][key] + "+" * int(p1) if key else "?"
        return f"MATCH_SLOT[{i}] {item}"
    return kind


def action_name(obs, schema, action):
    """Keep source and target indices so duplicate cards and monsters are unambiguous."""
    verb, i, target = str(VERB[action]), SOURCE[action], LAYOUT["tgt_row"][action]
    if verb == "CHOOSE_OPTION":
        return _option(obs, schema, i)
    if verb in ("PLAY", "SELECT_CARD"):
        card = obs["cards"][i]
        name = _card(card) + (f" {card[13]}G" if card[13] else "")
    elif verb in ("USE_POTION", "DISCARD_POTION"):
        name = NAMES["potion"][obs["potions"][i, 1]]
    else:
        return verb
    label = f"{verb}[{i}] {name}"
    if target >= 0:
        label += f" -> [{target}] {NAMES['monster'][obs['monsters'][target, 0]]}"
    return label


def describe(obs, schema):
    """Return JSON-safe fields and integer action IDs for an unbatched Runs observation."""
    state = {c.name: int(obs["scalars"][c.offset]) for c in schema["scalars"].columns}
    result = {
        k: state[k]
        for k in ("act", "floor", "turn", "hp", "max_hp", "block", "energy", "gold", "deck_size")
    }
    hidden = state["runic_dome"]
    result.update(
        decision=schema.enums["decision_kind"][state["decision_kind"]],
        purpose=schema.enums["select_purpose"][state["select_purpose"]],
        room=schema.enums["room_symbol"][state["room_kind"]],
        boss=NAMES["encounter"][state["act_boss_id"]],
        event=NAMES["event"][state["event_id"]],
        incoming=None if hidden else state["incoming_max"],
        keys=[k for k in ("ruby", "emerald", "sapphire") if state[k + "_key"]],
        relics=[
            NAMES["relic"][r[0]] + (f" ({r[1]})" if r[1] >= 0 else "")
            for r in obs["relics"]
            if r[0]
        ],
        potions={i: NAMES["potion"][p[1]] for i, p in enumerate(obs["potions"]) if p[1]},
        legal={int(a): action_name(obs, schema, a) for a in np.flatnonzero(obs["mask"])},
    )
    if state["turn"]:
        enemies = {}
        for i, m in enumerate(obs["monsters"]):
            if not m[0]:
                continue
            intent = "HIDDEN" if hidden else schema.enums["intent"][m[6]]
            if not hidden and m[8]:
                intent += f" {m[7]}x{m[8]}"
            enemies[i] = f"{NAMES['monster'][m[0]]} HP={m[3]}/{m[4]} block={m[5]} {intent}"
        result.update(
            enemies=enemies,
            powers=[
                f"{schema.enums['power_owner'][owner]} {NAMES['power'][power]} {amount}"
                for owner, power, amount in obs["powers"][:, :3]
                if power
            ],
            hand={
                i: f"{_card(c)} cost={c[6]}"
                for i, c in enumerate(obs["cards"])
                if c[1] == schema.code("loc", "HAND")
            },
            played=state["cards_played_this_turn"],
            draw=state["draw_size"],
            discard=state["discard_size"],
        )
    else:
        deck = Counter()
        for c in obs["cards"]:
            if c[1] == schema.code("loc", "DECK"):
                deck[_card(c)] += int(c[3])
        result["deck"] = dict(deck)
    offers = [_card(c) for c in obs["cards"] if schema.enums["loc"][c[1]].startswith("OFFER_")]
    if offers:
        result["offers"] = offers
    return result
