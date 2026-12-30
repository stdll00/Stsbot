"""Public deck evidence for Silent decisions the wave7 reward ranking can miss."""

from .silent_credit import RewardView
from .silent_draft import DAMAGE, FILLER
from .silent_guide import POISON
from .tactics import CARDS, SOURCE, VERB

DISCARD_PAYOFFS = {"Tactician", "Reflex", "Underhanded Strike", "Eviscerate"}
DISCARD_RELICS = {"HoveringKite", "Tingsha", "Tough Bandages"}
HITS = (DAMAGE - set(POISON)) | {
    "Poisoned Stab",
    "Cloak And Dagger",
    "Infinite Blades",
    "Eviscerate",
}
# Suggest a different pick only against a pass, small attack or replaceable support.
FLEXIBLE = FILLER | {"", "Dodge and Roll", "Deflect", "Blur", "Escape Plan"}


def evaluate(offer, proposal):
    """Offer an alternative for review. The caller still requires an explicit reply."""
    held = offer["counts"]
    options = offer["choices"]
    names = offer["names"]
    old = names[options.index(proposal)] if proposal in options else None
    payoff = sorted(
        DISCARD_PAYOFFS.intersection(held) | DISCARD_RELICS.intersection(offer["relics"])
    )
    damage = sum(held.get(c, 0) for c in DAMAGE | {"Cloak And Dagger"})
    attacks = sum(held.get(c, 0) for c in HITS)
    poison = sum(held.get(c, 0) for c in POISON)
    early = offer["act"] == 1 and damage < 2
    candidates = []
    preferred = []
    for action, name, up in zip(options, names, offer["up"], strict=True):
        copies = held.get(name, 0)
        if name == "Acrobatics":
            # A second copy needs both a discard outlet's payoff and room to spend energy.
            energy = offer["energy_master"] >= 4 or "Tactician" in held or "HoveringKite" in payoff
            if copies and not (copies == 1 and payoff and energy):
                continue
            # Don't give up the first immediate damage source just for card draw.
            ready = bool(payoff or energy or not early or up or old not in DAMAGE)
            replace = ready and (old in FLEXIBLE or (old == "Catalyst" and not poison))
        elif name == "Terror" and not copies:
            # Vulnerable helps attacks and shivs, never poison damage.
            replace = (attacks > 0 or (early and not poison)) and old in FLEXIBLE
        else:
            continue
        if replace:
            preferred.append(action)
        candidates.append({"id": action, "card": name, "upgraded": bool(up), "held": copies})
    if not candidates:
        return None
    # Competing pivots, non-card actions (e.g. Singing Bowl), and premium cards stay
    # with the original suggestion. Always show both candidates to the reviewer.
    choice = preferred[0] if len(preferred) == 1 and len(candidates) == 1 else proposal
    return {
        "proposal": choice,
        "wave7": proposal,
        "candidates": candidates,
        "discard_payoffs": payoff,
        "damage_sources": damage,
        "attack_sources": attacks,
        "poison_sources": poison,
        "base_energy": offer["energy_master"],
        "short_on_early_damage": early,
    }


def pivot(obs, schema, proposal):
    if obs["scalars"][schema.col("scalars", "decision_kind")] != schema.code(
        "decision_kind", "CARD_REWARD"
    ) or VERB[proposal] in ("USE_POTION", "DISCARD_POTION"):
        return None
    offer = RewardView(schema).describe({k: v[None] for k, v in obs.items()}, 0)
    return evaluate(offer, proposal) if offer else None


def tactical_pick(plan):
    """Replace only a pass, only with a supported first Acrobatics."""
    prior = plan["wave7"]
    if VERB[prior] != "SKIP" or plan["proposal"] == prior:
        return prior
    card = plan["candidates"][0]
    ready = plan["discard_payoffs"] or (plan["base_energy"] >= 4 and plan["damage_sources"] >= 2)
    if ready and card["card"] == "Acrobatics" and not card["held"]:
        return plan["proposal"]
    return prior


def boss_window(obs, schema, previous):
    """Return (first decision, inclusive last turn). A window never crosses floors."""
    state = obs["scalars"]
    turn = int(state[schema.col("scalars", "turn")])
    room = state[schema.col("scalars", "room_kind")]
    if turn <= 0 or room != schema.code("room_symbol", "BOSS"):
        return None
    floor = state[schema.col("scalars", "floor")]
    if not previous or previous["floor"] != floor or "boss_until" not in previous:
        return True, 0
    n = previous.get("control")
    if n is None:
        limit = previous["boss_until"]
    else:
        limit = previous["turn"] + n - 1 if n else 0
    return False, limit if turn <= limit else 0


def review(obs, schema, previous, proposal, reason):
    """Focus on deck decisions, boss planning, and existing high-risk exceptions."""
    window = boss_window(obs, schema, previous)
    if window is not None:
        first, until = window
        reason = "boss_opening" if first else "boss_control" if until else None
        return reason, {"boss_until": until}

    plan = pivot(obs, schema, proposal)
    if plan:
        # Keep the original wave7 comparison, even when tactics recommends a draw.
        return "deck_pivot", {"pivot": plan}

    # A first pick that gets erased at the next removal or transform isn't useful.
    st = obs["scalars"]
    if (
        st[schema.col("scalars", "decision_kind")] == schema.code("decision_kind", "DECK_SELECT")
        and VERB[proposal] == "SELECT_CARD"
        and schema.enums["select_purpose"][st[schema.col("scalars", "select_purpose")]]
        in ("REMOVE", "TRANSFORM")
        and CARDS[obs["cards"][SOURCE[proposal], 0]] in ("Acrobatics", "Terror")
    ):
        reason = "protect_card"
    if reason == "heavy_attack":
        # Keep the last chance to block before a nonlethal hit consumes most HP.
        danger = int(st[schema.col("scalars", "incoming_max")]) - int(
            st[schema.col("scalars", "block")]
        )
        if 2 * danger < st[schema.col("scalars", "hp")]:
            reason = None
    if reason in ("contested_card", "rest_or_upgrade"):
        reason = None
    return reason, {}
