"""Experimental end-deck features. Points describe potential, never a win probability."""

from collections import Counter

from .deck_power import DeckPower

MULTI = ("Tantrum", "FlyingSleeves", "Ragnarok")
HAND = "TalkToTheHand"


def hit_counts(deck):
    def copies(name):
        return deck.get(name, 0) + deck.get(name + "+", 0)

    return copies(HAND), sum(map(copies, MULTI))


def hit_points(deck):
    hands, attacks = hit_counts(deck)
    if not hands or not attacks:
        return 0
    return 6 + 2 * (hands >= 2) + 2 * (attacks >= 2)


def evaluate(hero, deck, relics=(), *, hits=False):
    """Count working partners in a public master deck. Upgrades have a '+' suffix."""

    def count(*names):
        return sum(deck.get(key, 0) for name in names for key in (name, name + "+"))

    if hero == "silent":
        parts = DeckPower.evaluate(hero, deck, relics)
        poison = count(
            "Poisoned Stab",
            "Deadly Poison",
            "Noxious Fumes",
            "Crippling Poison",
            "Bouncing Flask",
            "Corpse Explosion",
            "Envenom",
        )
        catalysts = count("Catalyst")
        triple = deck.get("Catalyst+", 0)
        copy = count("Burst", "Night Terror")
        # Unupgraded Catalyst doubles. A second tripling needs a second + or a copy effect.
        parts["poison"] = 0
        if poison and catalysts:
            parts["poison"] = 3 + 2 * min(2, poison) + 3 * bool(triple)
            if catalysts >= 2 or copy:
                parts["poison"] += 3
            if triple >= 2 or (triple and copy):
                parts["poison"] += 5
        parts["cover"] = 4 * min(2, count("Wraith Form v2"))
        parts["carry"] = 4 * (count("Blur") >= 2 and count("Footwork", "Backflip") > 0)
        return parts

    if hero == "watcher":
        independent = {"hits": hit_points(deck)} if hits else {}
        if "Velvet Choker" in relics or "Snecko Eye" in relics:
            return independent
        parts = DeckPower.evaluate(hero, deck, relics)
        parts.update(independent)
        # "calm" is 7 for unconditional energy balance, 4 when Fear No Evil
        # needs an attack intent. Neither alone establishes a repeatable hand.
        if parts["calm"]:
            parts["compact"] = 4 * (sum(deck.values()) <= 16)
            parts["fortress"] = 3 * bool(count("MentalFortress"))
        return parts

    if hero == "defect":
        frost = count("Cold Snap", "Coolheaded", "Glacier", "Chill", "Rainbow")
        focus = count("Defragment", "Consume") + int("DataDisk" in relics)
        focus += deck.get("Defragment+", 0)
        bias = count("Biased Cognition")
        protected = count("Core Surge", "Panacea") or {
            "OrangePellets",
            "ClockworkSouvenir",
        }.intersection(relics)
        slots = count("Capacitor") + int("Inserter" in relics)
        return {
            "frost": 2 * min(2, frost),
            "focus": (3 * min(3, focus) + (5 if protected else 2) * bool(bias)) if frost else 0,
            "capacity": 4 * (frost >= 2 and bool(focus or bias) and bool(slots)),
            "echo": 4 * (bool(count("Echo Form")) and bool(frost or focus or bias)),
        }

    if hero == "ironclad":
        # A separate reference only. No LainXt model is used for Ironclad.
        block = count("Impervious", "Power Through", "Shrug It Off", "Flame Barrier", "Second Wind")
        retain = bool(count("Barricade"))
        return {
            "retain": 4 * (retain and bool(block)),
            "double": 6 * (retain and bool(block) and bool(count("Entrench"))),
            "slam": 4 * (retain and bool(block) and bool(count("Body Slam"))),
        }
    raise ValueError(f"Unknown character: {hero}")


def rank(hero, deck, relics, offers, preference=None, *, hits=False):
    """Explain each hypothetical addition. Break pattern ties with optional pick probabilities."""
    base = evaluate(hero, deck, relics, hits=hits)
    rows = []
    for name in ("", *offers):
        after = Counter(deck)
        if name:
            after[name] += 1
        parts = evaluate(hero, after, relics, hits=hits)
        changes = {k: parts.get(k, 0) - base.get(k, 0) for k in sorted(parts.keys() | base.keys())}
        rows.append(
            {
                "card": name,
                "gain": sum(changes.values()),
                "changes": {k: v for k, v in changes.items() if v},
                "preference": preference[name] if preference is not None else 0,
            }
        )
    return sorted(rows, key=lambda r: (r["gain"], r["preference"]), reverse=True)


def main():
    import argparse
    import json

    from .tactics import CARDS, RELICS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hero", choices=["silent", "watcher", "defect", "ironclad"])
    p.add_argument("--deck", nargs="+", required=True, help="Engine IDs, repeated for copies")
    p.add_argument("--relics", nargs="*", default=[])
    p.add_argument("--offers", nargs="*", default=[])
    p.add_argument("--hits", action="store_true", help="Include Watcher multi-hit defense")
    args = p.parse_args()
    for key in args.deck + args.offers:
        if key.removesuffix("+") not in CARDS[1:]:
            p.error(f"Unknown card ID: {key}")
    for key in args.relics:
        if key not in RELICS[1:]:
            p.error(f"Unknown relic ID: {key}")
    deck = Counter(args.deck)
    parts = evaluate(args.hero, deck, args.relics, hits=args.hits)
    print(
        json.dumps(
            {
                "points": sum(parts.values()),
                "parts": parts,
                "choices": rank(args.hero, deck, args.relics, args.offers, hits=args.hits),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
