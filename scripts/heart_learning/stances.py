"""Extend a successful Watcher search budget to one other visible stance."""

from dataclasses import replace

from stsbot.a20.heart_value import Search

from .files import digest, read
from .research import inherited, leader, regularization_trial


def target(history, character):
    """Allow one diagnostic after updating the value model on certified paths."""
    if character != "watcher" or not any(r["proposal"].get("study_penalty") for r in history[-2:]):
        return None
    if regularization_trial(history) or any("stance_coverage" in r["proposal"] for r in history):
        return None
    first = next((r for r in history if r["proposal"]["search"].get("wrath_width")), None)
    if first is None or first["incremental_kills"] <= 0:
        return None
    best = leader(history)
    original = best["proposal"]
    if (
        not original["search"].get("wrath_width")
        or original["search"].get("advice")
        or "middle_round" in original
    ):
        return None
    return best


def propose(parent, observations):
    """Require excess terminal losses relative to both wins and overall exposure."""
    decisions, losses, wins = ([0] * 4 for _ in range(3))
    rows = list(observations)
    total = sum(n for _, n, _, _ in rows)
    won = sum(success for success, *_ in rows)
    lost = len(rows) - won
    if not won or not lost:
        return None
    for success, _, warnings, last in rows:
        for stance, count in enumerate(warnings):
            decisions[stance] += count
        if last is not None:
            (wins if success else losses)[last] += 1
    rates = {}
    for i in (0, 1, 3):
        if not 0 < decisions[i] <= decisions[2]:
            continue
        excess = losses[i] * won - wins[i] * lost
        if excess > 0 and losses[i] * total > decisions[i] * lost:
            rates[i] = excess / decisions[i]
    if not rates:
        return None
    stance = max(rates, key=rates.get)
    original = parent["proposal"]
    return {
        "question": "Can extra search in another visibly threatened stance recover more wins?",
        "parent": parent["round"],
        "focus": None,
        "fixed_state_weights": True,
        "search": replace(Search(**original["search"]), extra_stance=stance).export(),
        "penalty": original["penalty"],
        "stance_coverage": {
            "losses": lost,
            "wins": won,
            "calls": total,
            "last_in_losses": losses,
            "last_in_wins": wins,
            "warnings": decisions,
            "affected": [i for i, (_, _, counts, _) in enumerate(rows) if counts[stance]],
        },
        **inherited(original),
        "seeds": [],
    }


def reusable(root, proposal, record, history):
    """Replay establishes which development games never enter the new condition.

    Only a change in that condition is allowed. The full earlier action sequence
    remains valid by induction for games where no decision uses the new budget.
    """
    index = proposal["parent"]
    folder = root / "rounds" / f"{index:03d}"
    before = read(folder / "model.json")
    previous = read(folder / "development.jsonl.gz")
    search = dict(before["search"], extra_stance=proposal["search"]["extra_stance"])
    if (
        digest(before) != history[index]["model"]
        or dict(before, search=search) != record
        or digest(previous) != history[index]["development"]
    ):
        raise ValueError("Cannot reuse decisions with other changes to the policy")
    affected = set(proposal["stance_coverage"]["affected"])
    if not affected or affected - set(range(len(previous))):
        raise ValueError("Invalid affected development games")
    keep = {r["seed"]: r for i, r in enumerate(previous) if i not in affected}
    costs = [r["arms"][1]["stats"] for r in keep.values()]
    return keep, {
        "round": index,
        "entrances": len(keep),
        "calls": sum(s["calls"] for s in costs),
        "nodes": sum(s["nodes"] for s in costs),
        "inference_seconds": round(sum(s["seconds"] for s in costs), 6),
    }
