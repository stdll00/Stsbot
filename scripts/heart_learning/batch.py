"""Resume a fixed network batch at the same frontier, without repacking games."""

import hashlib
from math import isfinite
from time import perf_counter

import numpy as np
from sts_env import replay_episodes

from scripts.watcher_fresh_battles import check_start
from stsbot.a20.environment import config_for

from .files import digest, read, write


def observation(game, slots):
    """Compare the complete live input, including action masks, in batch order."""
    signature = hashlib.sha256()
    for _, table in sorted(game.observe().items()):
        signature.update(table[slots].tobytes())
    return signature.hexdigest()


class BatchProgress:
    """Keep finished starts and just the played moves for each unfinished slot."""

    def __init__(self, path, spec, device, start, seeds, *, interval=512):
        self.path = path
        self.binding = digest([spec, device, start, seeds])
        self.seeds = seeds
        self.start = start
        self.threads = spec["threads"]
        self.interval = interval
        self.ticks = 0
        self.finished = []
        self.previous = 0
        self.begin = perf_counter()

    def checkpoint(self, game, positions, lengths, moves, reached, guard):
        self.ticks += 1
        if self.ticks % self.interval or len(self.finished) == len(self.seeds):
            return
        slots = np.flatnonzero(positions < len(self.seeds))
        data = {
            "binding": self.binding,
            "moves": [moves[i, : lengths[i]].tolist() for i in slots],
            "positions": positions.tolist(),
            "reached": reached.tolist(),
            "guard": guard.costs.tolist() if guard is not None else None,
            "observation": observation(game, slots),
            "seconds": self.previous + (perf_counter() - self.begin),
        }
        header = dict(data, checksum=digest([data, self.finished]))
        write(self.path, [header, *self.finished])

    def restore(self, game, positions, lengths, moves, reached, guard):
        if not self.path.is_file():
            return []
        header, *rows = read(self.path)
        checksum = header.pop("checksum")
        if (
            header["binding"] != self.binding
            or checksum != digest([header, rows])
            or not isfinite(header["seconds"])
            or header["seconds"] < 0
            or (guard is None) != (header["guard"] is None)
        ):
            raise ValueError("Different batch checkpoint")

        # Each slot consumes its own strided queue. Verify every completed index
        # before reconstructing the active games from their Neow prefixes.
        width = len(positions)
        for row in rows:
            slot = (row["index"] - self.start) % width
            index = int(positions[slot])
            if index >= len(self.seeds):
                raise ValueError("Too many starts in batch checkpoint")
            check_start(self.seeds[index], row, self.start + index)
            positions[slot] += width
        slots = np.flatnonzero(positions < len(self.seeds))
        paths = header["moves"]
        if not len(slots) or positions.tolist() != header["positions"] or len(paths) != len(slots):
            raise ValueError("Different batch positions")
        reached[:] = header["reached"]
        if guard is not None:
            guard.costs[:] = header["guard"]
        seeds = [self.seeds[positions[i]] for i in slots]
        for i, path in zip(slots, paths, strict=True):
            lengths[i] = len(path)
            moves[i, : len(path)] = path
        episodes, _ = replay_episodes(
            config_for(game.character),
            seeds,
            [action for path in paths for action in path],
            np.cumsum([0, *map(len, paths)]),
            num_threads=self.threads,
        )
        view = game.observe()
        for slot, episode in zip(slots, episodes, strict=True):
            if episode is None:
                raise ValueError("Terminal game in a live batch checkpoint")
            game.env.load_episode(int(slot), episode)
            for key, value in episode.observation().items():
                view[key][slot] = value[0]
        if not np.array_equal(game.env.episode_seeds()[slots], np.asarray(seeds, dtype=np.uint64)):
            raise ValueError("Different restored Neow seeds")
        if observation(game, slots) != header["observation"]:
            raise ValueError("Different restored observations")
        self.previous = header["seconds"]
        self.finished = rows
        return rows
