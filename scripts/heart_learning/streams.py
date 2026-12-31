"""Check seed identities across characters without reading any game outcome."""

from collections import Counter

import numpy as np
from sts_env import EVAL_BIT, eval_seed

from scripts.watcher_coverage import sources
from scripts.watcher_fresh import PLAN

from . import cohorts, panels, routes
from .files import read


def groups(roots, through):
    """Include the requested rounds, earlier selections and additional training streams."""
    for character, root in roots.items():
        if character == "watcher":
            old = read(PLAN)
            pilot = old["excluded_pilot"]
            yield "pilot", [eval_seed(int(pilot["master"]), i) for i in range(pilot["n"])]
            yield "dev", panels.seeds(old)
            yield "train", [row["seed"] for _, row in sources()]
        else:
            if character == "silent":
                yield "prior_training", routes.draft_starts()
                yield "prior_training", routes.boss_starts()
                yield "pilot", routes.deck_pilot()
                yield "pilot", routes.prior_silent_panels()
            yield "train", [row["seed"] for row in cohorts.saved(character)]
            yield "train", panels.seeds(panels.plan(character, "train"))
            yield "dev", panels.seeds(panels.plan(character, "dev"))
        last = max([through, *(int(p.parent.name) for p in root.glob("cycles/*/selection.json"))])
        # Replenishment ordinals advance independently of release attempts.
        extra = sum(1 for _ in root.glob("study/rounds/*/supply/plan.json"))
        # Even shorter training routes reserve the whole ordinal so the unused
        # tail of that stream cannot later be opened as a different split.
        for i in range(2, max(last, 1 + extra) + 1):
            yield "train", panels.seeds(panels.plan(character, "train", i))
        extensions = sum(1 for _ in root.glob("study/rounds/*/extra-dev/plan.json"))
        if (last >= 3 and character in ("silent", "defect")) or (
            character in ("ironclad", "defect") and not extensions
        ):
            extensions += 1  # Also check the next prospective development stream.
        for i in range(2, 2 + extensions):
            yield "dev", panels.seeds(panels.plan(character, "dev", i))
        for i in range(1, last + 1):
            for role in ("validation", "final"):
                yield role, panels.seeds(panels.plan(character, role, i))


def count_distinct(streams):
    """Use packed integers for the combined check over millions of Neow starts."""
    counts = Counter()
    blocks = []
    for role, seeds in streams:
        block = np.asarray(seeds, dtype=np.uint64) & np.uint64(EVAL_BIT - 1)
        counts[role] += len(block)
        blocks.append(block)
    values = np.concatenate(blocks)
    values.sort()
    if np.any(values[1:] == values[:-1]):
        raise ValueError("Repeated game seed across character studies or split plans")
    return dict(counts)


def check(roots, through):
    if through < 1:
        raise ValueError("Positive number of seed plans required")
    counts = count_distinct(groups(roots, through))
    print("distinct planned seeds", sum(counts.values()), counts, flush=True)
    return counts
