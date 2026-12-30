"""Do first changes on winning lines survive a new draw of all hidden information?"""

import argparse
import csv
from pathlib import Path

import torch
from sts_env import train_seed
from sts_env._native import EnvEpisode

from scripts.silent_forecast import CONFIG, DEFAULT_BATCH, Pilot, write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import PairRunner, fork, name, previous_map
from scripts.silent_pairs_fit import DATA, terminal
from stsbot.a20.compare import mcnemar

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


def outcomes(record):
    """Matched gains/losses, conditional on one specific public prefix."""
    for label, follow in (("actor", lambda side: side[0]), ("best_second", max)):
        pairs = [(follow(a), follow(b)) for a, b in record["draws"]]
        for floor in (17, 34, 50, 55, 56, 57):
            before = sum(a[0] >= floor for a, _ in pairs)
            after = sum(b[0] >= floor for _, b in pairs)
            both = sum(min(a[0], b[0]) >= floor for a, b in pairs)
            gain, loss = after - both, before - both
            yield {
                **{k: v for k, v in record.items() if k != "draws"},
                "continuation": label,
                "draws": len(pairs),
                "target": floor if floor < 57 else "heart_killed",
                "original": before,
                "changed": after,
                "gained": gain,
                "lost": loss,
                "p": float(f"{mcnemar(gain, loss):.8g}"),
            }


def report(source, samples, output, draws):
    records, lines = [], []
    for row in read(source):
        selected = winning_edit(row)
        if not selected:
            continue
        offer, kind = selected
        (record,) = read(samples / f"{row['index']:05d}.jsonl.gz")
        if (
            row["index"] != record["index"]
            or offer["step"] != record["step"]
            or offer["floor"] != record["floor"]
            or kind != record["kind"]
            or name(offer, "prior") != record["prior"]
            or name(offer, "other") != record["other"]
            or len(record["draws"]) != draws
        ):
            raise ValueError("Different sensitivity sample")
        records.append(record)
        lines.extend(outcomes(record))
    if not lines:
        raise ValueError("No winning interventions")
    write_rows(output / "draws.jsonl.gz", records)
    with (output / "sensitivity.csv").open("w", encoding="utf8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=lines[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DATA / "search" / "wins.jsonl.gz")
    p.add_argument("--index", type=int, action="append")
    p.add_argument("--draws", type=int, default=512)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--report", type=Path, help="Summarize all completed samples into this directory"
    )
    args = p.parse_args()
    if not 1 <= args.draws <= 4096:
        p.error("Expected 1 to 4096 draws")
    if args.report:
        if args.index:
            p.error("A sensitivity report includes every winning intervention")
        report(args.source, args.output_dir, args.report, args.draws)
        return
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
