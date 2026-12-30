"""Do first changes on winning lines survive a new draw of all hidden information?"""

import argparse
from pathlib import Path

import torch
from sts_env import train_seed
from sts_env._native import EnvEpisode

from scripts.silent_forecast import CONFIG, DEFAULT_BATCH, Pilot, write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import PairRunner, fork, name, previous_map
from scripts.silent_pairs_fit import DATA, terminal

SAMPLES = 918545


def winning_edit(row):
    """Precedence is fewer changes, then earlier decision. Exclude existing wins."""
    if not row["heart_killed"]:
        for kind in ("single", "double"):
            for root in row["branches"]:
                if root.get(kind, {}).get("heart_killed"):
                    return root["first"], kind


class Probe(PairRunner):
    """Use the two sides of a fresh, shared world as roots for the same second-offer search."""

    def __init__(self, pilot, parent, offer, draws):
        self.parent = parent
        self.offer = offer
        rows = [{"branches": [{"first": offer}, {"first": offer}]} for _ in range(draws)]
        super().__init__(pilot, rows)

    def starts(self):
        step = self.offer["step"]
        prefix = self.parent["actions"][:step]
        previous = previous_map(self.parent, step)
        seed = int(self.parent["game_seed"])
        original = EnvEpisode(CONFIG, seed)
        for action in prefix:
            if original.step(action):
                raise ValueError("Invalid prefix")
        for i in range(len(self.rows)):
            world = original.copy()
            world.determinize(int(train_seed(SAMPLES, self.parent["index"], 4096 * step + i)))
            public = self.view.describe(world.observation(), 0)
            if not public or any(self.offer[k] != v for k, v in public.items()):
                raise ValueError("Resampling changed the visible card decision")
            for side, key in enumerate(("prior", "other")):
                yield fork(
                    (i, side, "single"), seed, prefix.copy(), previous, world, self.offer[key]
                )


def probe(pilot, row, draws):
    offer, kind = winning_edit(row)
    runner = Probe(pilot, row, offer, draws)
    samples = [
        [[terminal(r[k]) for k in ("single", "double") if k in r] for r in trial["branches"]]
        for trial in runner.search()
    ]
    # Each side uses its own next offer. Compare the actor continuation and the
    # best available continuation separately. Never pick among different worlds.
    return {
        "index": row["index"],
        "step": offer["step"],
        "floor": offer["floor"],
        "kind": kind,
        "prior": name(offer, "prior"),
        "other": name(offer, "other"),
        "draws": samples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DATA / "search" / "wins.jsonl.gz")
    p.add_argument("--index", type=int, action="append")
    p.add_argument("--draws", type=int, default=512)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.draws <= 4096:
        p.error("Expected 1 to 4096 draws")
    torch.set_num_threads(1)
    pilot = Pilot(DEFAULT_BATCH, "combined")
    found = set()
    for row in read(args.source):
        index = row["index"]
        if (args.index and index not in args.index) or not winning_edit(row):
            continue
        result = probe(pilot, row, args.draws)
        write_rows(args.output_dir / f"{index:05d}.jsonl.gz", [result])
        found.add(index)
        print(index, result["prior"], result["other"], args.draws, "draws", flush=True)
    if not found or (args.index and found != set(args.index)):
        raise ValueError("Missing winning intervention")


if __name__ == "__main__":
    main()
