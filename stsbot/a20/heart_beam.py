"""Native, public-information lookahead for Watcher versus the Heart."""

import numpy as np

from .review import V
from .tactics import VERB

# Turn boundaries, independent samples of hidden information, paths per sample.
BUDGETS = {"two": (2, 2, 12), "wide": (2, 4, 18), "deep": (3, 3, 12)}
PLAYER = {
    "Strength": 18,
    "Dexterity": 14,
    "Controlled": 14,  # Mental Fortress
    "Adaptation": 32,  # Rushdown
    "LikeWaterPower": 5,
    "DevotionPower": 10,
    "DevaForm": 12,
    "Thorns": 14,
    "Buffer": 65,
    "BattleHymn": 16,
    "EstablishmentPower": 8,
    "Mantra": 4,
    "Ritual": 31,
    "Artifact": 20,
    "Weakened": -9,
    "Vulnerable": -12,
    "Frail": -9,
    "WaveOfTheHandPower": 6,
    "Plated Armor": 8,
    "Next Turn Block": 4,
    "IntangiblePlayer": 110,
}
HEART = {
    "BlockReturnPower": 31,  # Talk to the Hand
    "Vulnerable": 20,
    "Weakened": 17,
    "Artifact": -4,
    "Strength": -6,
}


class HeartBeam:
    """Score complete turns in sampled worlds. Commit only the first legal move."""

    characters = ("watcher",)
    depth = 12
    carry_width = 6
    hp_filter = None

    def __init__(self, game, mode):
        if game.character not in self.characters:
            raise ValueError("Heart beam requires Watcher")
        self.game = game
        self.turns, self.trials, self.width = BUDGETS[mode]
        self.allowed = ~np.isin(VERB, ("DISCARD_POTION", "RESERVED"))
        self.clear = game.schema.col("events", "combat_won")
        self.calm = game.schema.code("stance", "CALM")
        self.wrath = game.schema.code("stance", "WRATH")
        self.weights = np.zeros((2, len(V["power"])))
        for owner, weights in enumerate((PLAYER, HEART)):
            for name, weight in weights.items():
                self.weights[owner, V["power"].index(name)] = weight
        self.potions = np.full(len(V["potion"]), 26)
        self.potions[0] = 0
        for name, value in {
            "FairyPotion": 110,
            "GhostInAJar": 100,
            "Ambrosia": 40,
            "EntropicBrew": 40,
            "Fire Potion": 16,
            "LiquidBronze": 10,
        }.items():
            self.potions[V["potion"].index(name)] = value
        self.nodes = 0

    def choose(self):
        """Return None outside the Heart or if the ordinary policy should take over."""
        obs = self.game.observe()
        state = obs["scalars"][0]
        if state[3] != 56:
            return None
        mask = obs["mask"][0]
        legal = np.flatnonzero(mask & self.allowed)
        if not len(legal):
            return None
        if len(legal) == 1:
            return int(legal[0])
        try:
            return self._search(int(state[9]), mask, legal)
        finally:
            self.game.env.pool_clear()

    def _values(self, out):
        """Value persistent effects at the boundary. Energy matters during expansion."""
        s = out["scalars"]
        powers = out["powers"]
        weights = self.weights[np.minimum(powers[:, :, 0], 1), powers[:, :, 1]]
        buff = (weights * powers[:, :, 2]).sum(1)
        stance = s[:, 61]
        potions = self.potions[out["potions"][:, :, 1]].sum(1)
        setup = buff + potions + 17 * (stance == self.calm) - 13 * (stance == self.wrath)
        value = 5.5 * s[:, 4] - out["monsters"][:, 0, 3] + setup
        # Unblocked damage might still be prevented by a later card in the sequence.
        incoming = np.maximum(0, s[:, 67] - s[:, 6])
        partial = (
            value
            + 19 * np.minimum(s[:, 7], 9)
            + 5.5 * s[:, 12]
            - 2 * np.minimum(incoming, s[:, 4] + 8)
            + 0.7 * np.minimum(s[:, 6], s[:, 67] + 5)
        )
        return value, partial, incoming

    @staticmethod
    def _bucket(out, value):
        """Approximate diversity key for pruning only, never a test for an actual loop."""
        s = out["scalars"]
        # Ignore the order in which cards occupy the ten hand slots.
        cards = out["cards"][:, :10]
        card = cards[:, :, 0]
        hand = (
            (card * 101 + cards[:, :, 4] * 23 + cards[:, :, 6]) * card * (cards[:, :, 1] == 1)
        ).sum(1)
        return (
            hand * 311
            + np.rint(value * 100).astype(np.int64) * 103470
            + 139 * s[:, 6]
            + 33071 * s[:, 7]
            + 31 * s[:, 0]
        )

    def _prune(self, sample, scores, bucket, opening, *, carry):
        """Keep the best distinct paths in each world independently."""
        width = self.carry_width if carry else self.width
        order = np.lexsort((-scores, sample))
        _, first = np.unique(bucket[order] * self.trials + sample[order], return_index=True)
        order = order[np.sort(first)]
        counts = np.bincount(sample[order], minlength=self.trials)
        rank = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
        return order[rank < width]

    @staticmethod
    def _regrets(best, legal):
        # Compare each move against the best finished line in the same world.
        # A pruned move is uncertain. Cap the influence of a single lucky sample.
        values = best[:, legal]
        top = np.max(values, axis=1, keepdims=True)
        if not np.isfinite(top).all():
            return None
        filled = np.where(np.isfinite(values), values, top - 175)
        return np.clip(top - filled, 0, 220)

    def _select(self, best, legal):
        regret = self._regrets(best, legal)
        return None if regret is None else int(legal[np.argmin(regret.mean(0))])

    def _record(self, best, samples, first, scores, finished, dead):
        """Completed losses also have finite scores. Keep that distinction for diagnostics."""
        np.maximum.at(best, (samples[finished], first[finished]), scores[finished])

    def _search(self, turn, mask, legal):
        env = self.game.env
        # A common set of synthetic shuffles for every candidate. Never pass None.
        samples = np.arange(self.trials)
        seeds = 67123 + turn * 7919 + samples * 202433
        roots, failed = env.pool_roots(np.zeros_like(samples), seeds, strict=False)
        if len(failed):
            return None
        masks = np.broadcast_to(mask, (self.trials, len(self.allowed)))
        wave = roots, samples, None, masks
        best = np.full((self.trials, len(mask)), -np.inf)
        for ahead in range(self.turns):
            wave = self._turn(wave, turn, ahead, best)
            if wave is None:
                break
        return self._select(best, legal)

    def _turn(self, wave, turn, ahead, best):
        env = self.game.env
        parents, samples, first, masks = wave
        final = ahead + 1 == self.turns
        boundaries = []
        for depth in range(self.depth):
            index, actions = np.nonzero(masks & self.allowed)
            if not len(index):
                env.pool_release(parents)
                break
            out = env.alloc_pool_block(len(index))
            batch = env.pool_expand(parents[index], actions, out)
            env.pool_release(parents)
            self.nodes += len(index)
            valid = (out["error_code"] == 0) & (out["truncated"] == 0)
            samples = samples[index]
            first = actions if first is None else first[index]
            s = out["scalars"]
            won = out["events"][:, self.clear] > 0
            done = out["terminated"] > 0
            # Meditate and Vault can cross a boundary without an END_TURN action.
            boundary = s[:, 9] > turn + ahead
            if self.hp_filter is not None:
                # Only prune states we would expand again. Keep terminal evidence
                # for each opening, even when two lines finish at different HP.
                expandable = valid & ~(won | done | (boundary & final))
                if depth + 1 == self.depth:
                    expandable &= boundary
                valid[self.hp_filter(out, batch, samples, expandable)] = False
            scores, partial, incoming = self._values(out)
            bucket = self._bucket(out, scores)
            scores[won] = 5000 - depth - 100 * ahead
            dead = done & ~won
            scores[dead] = -2500 + ahead * 280 - out["monsters"][dead, 0, 3]
            if final:
                scores[boundary & ~done & ~won] -= 0.23 * incoming[boundary & ~done & ~won]
            finished = valid & (won | done | (boundary & final))
            self._record(best, samples, first, scores, finished, dead)

            # Save completed turns separately so short lines do not crowd out longer ones.
            carry = valid & boundary & ~(done | won) & (not final)
            if carry.any():
                priority = scores - 0.62 * incoming + 9 * s[:, 7] + 2 * s[:, 12]
                boundaries.append(
                    tuple(x[carry] for x in (batch, samples, first, out["mask"], priority, bucket))
                )
            live = np.flatnonzero(valid & ~(boundary | done | won))
            if depth + 1 == self.depth or not len(live):
                env.pool_release(batch[~carry])
                break
            keep = live[
                self._prune(samples[live], partial[live], bucket[live], first[live], carry=False)
            ]
            release = ~carry
            release[keep] = False
            env.pool_release(batch[release])
            parents, samples, first, masks = (
                batch[keep],
                samples[keep],
                first[keep],
                out["mask"][keep],
            )

        if not boundaries:
            return None
        parents, samples, first, masks, scores, keys = (
            np.concatenate(column) for column in zip(*boundaries, strict=True)
        )
        keep = self._prune(samples, scores, keys, first, carry=True)
        env.pool_release(np.delete(parents, keep))
        return parents[keep], samples[keep], first[keep], masks[keep]


class CoveredBeam(HeartBeam):
    """Reserve the strongest surviving path per opening in addition to the shared beam."""

    def __init__(self, game, *, within_turn=False):
        super().__init__(game, "deep")
        self.within_turn = within_turn

    def _prune(self, sample, scores, bucket, opening, *, carry):
        keep = super()._prune(sample, scores, bucket, opening, carry=carry)
        if not (carry or self.within_turn) or len(keep) == len(scores):
            return keep
        # Deduplication can merge positions reached by different first actions.
        # Preserve the high-scoring shared paths in their original order, including ties.
        group = sample * len(self.allowed) + opening
        seen = np.zeros(self.trials * len(self.allowed), dtype=bool)
        seen[group[keep]] = True
        missing = np.flatnonzero(~seen[group])
        if not len(missing):
            return keep
        order = missing[np.argsort(-scores[missing], kind="stable")]
        _, first = np.unique(group[order], return_index=True)
        return np.concatenate([keep, order[np.sort(first)]])


def hand_buckets(out, base):
    """Group similar hands for pruning. The group is not a test for state equality."""
    s = out["scalars"]
    hand = out["cards"][:, :10]
    cards = np.where(hand[:, :, 1] == 1, hand[:, :, 0], 0).astype(np.int64)
    group = ((cards * cards).sum(1) * 127 + s[:, 13]) * 8 + s[:, 61]
    return np.column_stack((base, group))


def spread_order(scores, keys, width):
    """Keep the best half, then different hands, then backfill in original score order."""
    order = np.argsort(-scores, kind="stable")
    _, first = np.unique(keys[order, 0], return_index=True)
    order = order[np.sort(first)]
    if len(order) <= width:
        return order
    _, first = np.unique(keys[order, 1], return_index=True)
    priority = np.full(len(order), 2)
    priority[first] = 1
    priority[: width // 2] = 0
    chosen = np.argsort(priority, kind="stable")[:width]
    return order[np.sort(chosen)]


class SpreadBeam(HeartBeam):
    """Prefer different future hands within a fixed width per public sample."""

    def __init__(self, game, width):
        super().__init__(game, "deep")
        self.width = width
        self.carry_width = width // 2

    def _bucket(self, out, value):
        return hand_buckets(out, super()._bucket(out, value))

    def _prune(self, sample, scores, bucket, opening, *, carry):
        width = self.carry_width if carry else self.width
        groups = []
        for t in range(self.trials):
            i = np.flatnonzero(sample == t)
            groups.append(i[spread_order(scores[i], bucket[i], width)])
        return np.concatenate(groups)
