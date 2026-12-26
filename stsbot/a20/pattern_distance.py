"""Missing card slots in specific Heart engines, using only the current public deck."""


def gaps(hero, deck, relics):
    """Minimum additional cards per recipe, assuming upgraded copies are available."""

    def n(*names):
        return sum(deck.get(k, 0) + deck.get(k + "+", 0) for k in names)

    if hero == "silent":
        poison = n(
            "Poisoned Stab",
            "Deadly Poison",
            "Noxious Fumes",
            "Crippling Poison",
            "Bouncing Flask",
            "Corpse Explosion",
            "Envenom",
        )
        tripler = deck.get("Catalyst+", 0)
        copies = n("Burst", "Night Terror")
        draw = int(not n("Reflex")) + int(not n("Tactician"))
        discard = n("Acrobatics", "Calculated Gamble", "Prepared")
        return {
            "images": max(0, 2 - n("After Image")),
            "repeat": int(not poison) + int(not tripler) + int(tripler < 2 and not copies),
            "discard": max(0, 2 - discard) + draw,
        }
    if hero == "watcher":
        if "Snecko Eye" in relics or "Velvet Choker" in relics:
            return {}
        # Fear No Evil can provide Calm only on attack turns, as in DeckPower.
        wrath = 1 if n("Tantrum") or deck.get("Eruption+", 0) else 2 if n("Eruption") else 99
        calm = 1 if n("InnerPeace", "FearNoEvil") else 2 if n("Vigilance") else 99
        energy = 2 + int("VioletLotus" in relics)
        missing = min(
            w + c
            for w in (0, 1)
            for c in (0, 1)
            if (1 if w else wrath) + (1 if c else calm) <= energy
        )
        cycle = missing + int(not n("Adaptation"))
        return {"balanced": cycle, "guarded": cycle + int(not n("MentalFortress", "TalkToTheHand"))}
    if hero == "defect":
        frost = n("Cold Snap", "Coolheaded", "Glacier", "Chill", "Rainbow")
        focus = int(not n("Defragment", "Consume", "Biased Cognition") and "DataDisk" not in relics)
        slots = int(not n("Capacitor") and "Inserter" not in relics)
        return {
            "frost_focus": int(not frost) + focus,
            "capacity": max(0, 2 - frost) + focus + slots,
            "echo_focus": int(not frost) + focus + int(not n("Echo Form")),
        }
    raise ValueError(f"Unsupported character {hero}")


def progress(before, after):
    """Value the closest improved recipe once, even if several share an enabler."""
    improved = [(d, name) for name, d in after.items() if d < before[name]]
    if not improved:
        return {"plan": "", "missing": -1, "credit": 0}
    missing, name = min(improved)
    return {"plan": name, "missing": missing, "credit": {0: 6, 1: 3, 2: 1}.get(missing, 0)}
