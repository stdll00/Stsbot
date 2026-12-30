"""Matched Heart outcomes. Every policy receives exactly the same set of entrances."""

import math
from collections import Counter

from scripts.version_stats import paired_interval

from .battles import phase


def exact(gained, lost):
    """Two-sided exact McNemar test. Never round a p-value for the gate."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def arm_summary(rows, starts):
    wins = sum(s["win"] for s in rows)
    overflows = sum(s.get("overflow_calls", 0) for s in rows)
    losses = Counter(phase(s["end_turn"]) for s in rows if not s["win"])
    return {
        "kills": wins,
        "per_entrance": wins / len(rows) if rows else None,
        "per_start": wins / starts if starts else None,
        "turn4": sum(s["hp4"] is not None for s in rows),
        "losses": dict(losses),
        "nodes": sum(s["nodes"] for s in rows),
        "calls": sum(s["calls"] for s in rows),
        "fallback": sum(s["fallback"] for s in rows),
        **({"overflow_calls": overflows} if overflows else {}),
        **{
            key: sum(s.get(key, 0) for s in rows)
            for key in ("assist_calls", "failure_checks", "wide_calls", "reserved", "preserved")
            if any(key in s for s in rows)
        },
        "inference_seconds": (
            round(sum(s["seconds"] for s in rows), 6) if all("seconds" in s for s in rows) else None
        ),
    }


def summarize(pairs, *, starts=None):
    if len({int(r["seed"]) for r in pairs}) != len(pairs) or any(
        len(r["arms"]) != 2 for r in pairs
    ):
        raise ValueError("Duplicate seed or unpaired policies")
    if starts is not None and (starts <= 0 or starts < len(pairs)):
        raise ValueError("Invalid Neow denominator")
    left = [r["arms"][0]["stats"] for r in pairs]
    right = [r["arms"][1]["stats"] for r in pairs]
    gained = sum(b["win"] and not a["win"] for a, b in zip(left, right, strict=True))
    lost = sum(a["win"] and not b["win"] for a, b in zip(left, right, strict=True))
    both = [
        (a, b)
        for a, b in zip(left, right, strict=True)
        if a["hp4"] is not None and b["hp4"] is not None
    ]

    def change(key):
        return sum(b[key] - a[key] for a, b in both) / len(both) if both else None

    result = {
        "starts": starts,
        "entrances": len(pairs),
        "incumbent": arm_summary(left, starts),
        "candidate": arm_summary(right, starts),
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "p": exact(gained, lost),
        "common_turn4": len(both),
        "player_hp_change": change("hp4"),
        "boss_hp_change": change("boss4"),
    }
    if starts is not None:
        result["delta_pp"] = 100 * (gained - lost) / starts
        result["ci95_pp"] = [float(v) for v in paired_interval((0, gained, lost), starts)]
    return result


def relative_to(candidates, control):
    """Compare two rounds on identical development starts, in their original order."""
    if control is None:
        return summarize(candidates)
    pairs = []
    for a, b in zip(control, candidates, strict=True):
        if (a["seed"], a["index"]) != (b["seed"], b["index"]):
            raise ValueError("Mismatched development arms")
        pairs.append(dict(b, arms=[a["arms"][1], b["arms"][1]]))
    return summarize(pairs)


def gate(development, validation, final, attempt):
    """Spend at most .05 total across a sequence of fresh, disjoint release tests."""
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid release attempt")
    alpha = 0.05 / (attempt * (attempt + 1))
    for name, panel in [("development", development), ("validation", validation), ("final", final)]:
        if not panel or panel["gained"] <= panel["lost"]:
            return {"promote": False, "alpha": alpha, "reason": f"no verified gain on {name}"}
    if exact(final["gained"], final["lost"]) > alpha:
        return {"promote": False, "alpha": alpha, "reason": "insufficient paired evidence"}
    return {"promote": True, "alpha": alpha, "reason": "confirmed Heart kill gain"}
