"""Conservative HP comparisons inside one wave of synthetic Heart positions."""

import numpy as np

from .review import V


class HeartDominance:
    """Drop extra damage only when the remaining choices and resources match.

    Each call is local to one search depth. All branches start from the same deck.
    The screen below only narrows the set to compare. Neither that screen nor
    the beam's diversity key is evidence that two positions are interchangeable.
    """

    def __init__(self, game):
        self.env = game.env
        schema = game.schema
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.hp = schema.col("scalars", "hp")
        self.overflow = schema.col("scalars", "obs_overflow")
        self.fields = [
            c.offset
            for c in schema["scalars"].columns
            if c.name not in {"hp", "damage_taken_this_combat", "hp_lost_this_combat"}
        ]
        # Data tables include all card zones, modifiers, counters, potions, masks
        # and the Heart. Omit the redundant digests of the original observations.
        self.tables = [k for k in schema.obs_tables if k not in ("scalars", "hashes")]
        self.sensitive = np.zeros(len(V["relic"]), dtype=bool)
        for name in (
            "Red Skull",
            "Meat on the Bone",
            "Centennial Puzzle",
            "Runic Cube",
            "Self Forming Clay",
            "Lizard Tail",
        ):
            self.sensitive[V["relic"].index(name)] = True
        self.fairy = V["potion"].index("FairyPotion")
        self.pruned = 0

    def __call__(self, out, slots, sample, expandable):
        s = out["scalars"]
        hp = s[:, self.hp]
        rows = np.flatnonzero(expandable & (s[:, 0] == self.combat) & (s[:, self.overflow] == 0))
        if len(rows) < 2 or np.ptp(hp[rows]) == 0:
            return []

        # The engine supplies one digest per public table, scalars first. Exclude
        # that first digest because it includes HP. Collisions here merely cost
        # another full comparison, including the explicit scalar fields below.
        digests = out["hashes"][:, 1:].view(np.int64)[:, :, 0]
        signature = np.bitwise_xor.reduce(digests, axis=1) ^ sample
        order = rows[np.argsort(signature[rows], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(signature[order])) + 1]
        low = np.minimum.reduceat(hp[order], starts)
        high = np.maximum.reduceat(hp[order], starts)
        candidates = order[np.repeat(high != low, np.diff(np.r_[starts, len(order)]))]
        if not len(candidates):
            return []

        sensitive = self.sensitive[out["relics"][candidates, :, 0]].any(1)
        sensitive |= (out["potions"][candidates, :, 1] == self.fairy).any(1)
        candidates = candidates[~sensitive]
        if len(candidates) < 2:
            return []
        # Compare the simulated draw order and RNG streams for bookkeeping only.
        # No live-world identifier is ever requested, scored or logged.
        worlds = self.env.pool_world_sig(slots[candidates])
        context = s[candidates][:, self.fields]
        best = {}
        drop = []
        for j, i in enumerate(candidates):
            key = (
                sample[i],
                worlds[j].tobytes(),
                context[j].tobytes(),
                *(out[k][i].tobytes() for k in self.tables),
            )
            old = best.get(key)
            if old is None:
                best[key] = [i]
            elif hp[i] < hp[old[0]]:
                drop.append(i)
            elif hp[i] > hp[old[0]]:
                drop.extend(old)
                best[key] = [i]
            else:
                old.append(i)
        self.pruned += len(drop)
        return drop
