"""Offline diagnostic only. Trace multiple early-turn lines in a recorded Watcher fight."""

import numpy as np

from stsbot.a20.heart_beam import HeartBeam, spread_order


class RecordedLines:
    """Use the actual hidden state *only* to look for replayable witnesses after a game.

    This must never be used by an inference policy. trace() stops at the first
    observation of turn four. finish() separately searches for a terminal witness.
    """

    max_children = 2048

    def __init__(self, game, *, width=24, carry=12, depth=16, rank=None):
        self.game = game
        self.width, self.carry, self.depth = width, carry, depth
        self.rank = rank if rank is not None else HeartBeam(game, "deep")
        self.turn = game.schema.col("scalars", "turn")
        self.nodes = 0
        self.invalid = 0

    @staticmethod
    def distinct(scores, keys, width):
        if keys.ndim == 2:
            return spread_order(scores, keys, width)
        order = np.argsort(-scores, kind="stable")
        _, indices = np.unique(keys[order], return_index=True)
        return order[np.sort(indices)[:width]]

    def trace(self, count):
        return self._run(count, 3, opening=True)

    def finish(self, turns=12, *, first_turn=1):
        return self._run(self.carry, turns, opening=False, first_turn=first_turn)

    def _rank_wave(self, kids, out, paths, rows, moves):
        values, merit, incoming = self.rank._values(out)
        return values, merit, incoming, self.rank._bucket(out, values)

    def _run(self, count, turns, *, opening, first_turn=1):
        env = self.game.env
        self.witness = None
        self.last_turn = 0
        try:
            roots, failed = env.pool_roots(np.array([0]), None, strict=False)
            if len(failed):
                raise RuntimeError("Missing recorded episode")
            masks = self.game.observe()["mask"]
            paths = np.full((1, self.depth * turns), -1, dtype=np.int32)
            wave = roots, masks, paths
            if (
                not 1 <= first_turn <= turns
                or self.game.observe()["scalars"][0, self.turn] != first_turn
            ):
                raise ValueError("Search does not start on the requested turn")
            for turn in range(first_turn, turns + 1):
                self.last_turn = turn
                wave = self._turn(wave, turn, count if turn == turns else self.carry)
                if self.witness is not None:
                    if opening:
                        raise RuntimeError("Unexpected early victory")
                    return self.witness
                if wave is None:
                    return []
            if not opening:
                return []
            return [path[path >= 0].tolist() for path in wave[2]]
        finally:
            env.pool_clear()

    def _turn(self, wave, turn, width):
        env = self.game.env
        parents, masks, paths = wave
        completed = []
        for step in range(self.depth):
            rows, moves = np.nonzero(masks & self.rank.allowed)
            if not len(rows):
                env.pool_release(parents)
                break
            if len(rows) > self.max_children:
                raise RuntimeError("Too many simultaneous branches")
            out = env.alloc_pool_block(len(rows))
            kids = env.pool_expand(parents[rows], moves, out)
            env.pool_release(parents)
            self.nodes += len(kids)
            valid = (out["error_code"] == 0) & (out["truncated"] == 0)
            self.invalid += int((~valid).sum())
            won = out["events"][:, self.rank.clear] > 0
            if (won & valid).any():
                i = np.flatnonzero(won & valid)[0]
                path = paths[rows[i]]
                self.witness = [*path[path >= 0].tolist(), int(moves[i])]
                return None
            alive = valid & (out["terminated"] == 0)
            state = out["scalars"]
            boundary = alive & (state[:, self.turn] > turn)
            values, merit, incoming, keys = self._rank_wave(kids, out, paths, rows, moves)
            col = (turn - 1) * self.depth + step
            if boundary.any():
                at = np.flatnonzero(boundary)
                seq = paths[rows[at]]
                seq[:, col] = moves[at]
                priority = values - 0.62 * incoming + 9 * state[:, 7] + 2 * state[:, 12]
                completed.append((kids[at], out["mask"][at], seq, priority[at], keys[at]))
            live = np.flatnonzero(alive & ~boundary)
            if not len(live) or step + 1 == self.depth:
                env.pool_release(kids[~boundary])
                break
            keep = live[self.distinct(merit[live], keys[live], self.width)]
            drop = ~boundary
            drop[keep] = False
            env.pool_release(kids[drop])
            parents, masks, paths = kids[keep], out["mask"][keep], paths[rows[keep]]
            paths[:, col] = moves[keep]
        if not completed:
            return None
        roots, masks, paths, scores, keys = (
            np.concatenate(xs) for xs in zip(*completed, strict=True)
        )
        keep = self.distinct(scores, keys, width)
        env.pool_release(np.delete(roots, keep))
        return roots[keep], masks[keep], paths[keep]
