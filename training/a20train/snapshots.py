"""Late starts: the first decision on a boss floor, from recorded runs or from the runs in training."""

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
from sts_env import replay_episodes, replay_games
from sts_env._native import EnvEpisode

from .common import CHARACTERS, env_config, make_env

FLOORS = (16, 33, 50, 51, 55, 56)


def first_steps(floors, turns):
    """The first fight decision on every floor of FLOORS."""
    found = {}
    for f in FLOORS:
        at = np.flatnonzero((floors == f) & (turns > 0))
        if len(at):
            found[f] = int(at[0])
    return found


def collect(paths, character, limit):
    """Read Stsbot's run records. Only runs whose seed is not kept for our evaluations are used."""
    config = env_config(character)
    schema = make_env(1, 1, character, 1).schema()
    floor, turn = schema.col("scalars", "floor"), schema.col("scalars", "turn")
    found, seen = {f: [] for f in FLOORS}, set()
    for path in paths:
        op = gzip.open if path.suffix == ".gz" else open
        with op(path, "rt", encoding="utf8") as f:
            rows = [json.loads(x) for x in f]
        for r in rows:
            seed = int(r["game_seed"])
            if r.get("character", character) != character or r["floor"] < 33 or seed in seen:
                continue
            if r.get("ascension", 20) != 20:
                continue
            seen.add(seed)
            actions = np.asarray(r["actions"], np.int32)
            out = schema.alloc_rows(len(actions), ("scalars", "mask"))
            check = replay_games(
                config, [seed], actions, [0, len(actions)], None, out, num_threads=1
            )
            if check["status"][0] or check["t"][0] != len(actions):
                continue
            for f, t in first_steps(out["scalars"][:, floor], out["scalars"][:, turn]).items():
                if f == 16 and len(found[16]) >= limit:
                    continue
                if len(found[f]) < limit:
                    found[f].append([str(seed), actions[:t].tolist()])
    return found


def write(path, character, starts):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf8", compresslevel=3) as f:
        json.dump(
            {"character": character, "starts": {str(k): v for k, v in starts.items()}},
            f,
            separators=(",", ":"),
        )
    os.replace(temp, path)


class Store:
    """Starts by floor. New ones from training replace the oldest of their floor."""

    def __init__(self, character, path=None, size=500):
        self.config = env_config(character)
        self.size = size
        self.items = {f: [] for f in FLOORS}
        self.ready = {}
        self.decks = None
        if path:
            with gzip.open(path, "rt", encoding="utf8") as f:
                record = json.load(f)
            if record["character"] != character:
                raise SystemExit(f"{path} holds starts of {record['character']}")
            for f, rows in record["starts"].items():
                self.items[int(f)] = rows[-size:]

    def deck_starts(self, path):
        """Also start from an engine scenario file: boss states and Act 4 entries with given decks."""
        sts = {k: v for k, v in self.config["sts"].items() if k != "neow_ascension"}
        sts.update(sampler="file", scenarios=str(path), scenario_pick="seed", neow_fraction=0.0)
        self.decks = {**self.config, "sts": sts}
        self.draw_deck(np.random.default_rng(0))  # a bad file should fail now, not in an hour

    def draw_deck(self, rng):
        return EnvEpisode(self.decks, int(rng.integers(1 << 62)))

    def counts(self):
        return {f: len(v) for f, v in self.items.items()}

    def add(self, floor, seed, actions):
        self.items[floor].append([str(seed), list(actions)])
        del self.items[floor][: -self.size]

    def draw(self, rng, weights):
        """A resampled copy: public state as recorded, hidden draws, piles and streams redrawn."""
        floors = [f for f in FLOORS if self.items[f] and weights.get(f, 0) > 0]
        if not floors:
            return None
        p = np.array([weights[f] for f in floors], float)
        for _ in range(20):
            f = floors[rng.choice(len(floors), p=p / p.sum())]
            seed, actions = self.items[f][rng.integers(len(self.items[f]))]
            key = seed, len(actions)
            episode = self.ready.get(key)
            if episode is None:
                episode = replay_episodes(
                    self.config,
                    [int(seed)],
                    np.asarray(actions, np.int32),
                    [0, len(actions)],
                    None,
                    num_threads=1,
                )[0][0]
                if episode is None:
                    continue
                if len(self.ready) >= 4000:
                    self.ready.pop(next(iter(self.ready)))
                self.ready[key] = episode
            episode = episode.copy()
            try:
                episode.determinize(int(rng.integers(1 << 62)))
            except ValueError:  # Runic Dome in a fight cannot be redrawn
                continue
            return f, episode
        return None

    def write(self, path):
        write(path, self.config["sts"]["character"], self.items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path, nargs="+", help="run records (.jsonl.gz) of Stsbot")
    p.add_argument("--character", choices=CHARACTERS, default="defect")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    found = collect(a.records, a.character, a.limit)
    write(a.output, a.character, found)
    print({k: len(v) for k, v in found.items()})


if __name__ == "__main__":
    main()
