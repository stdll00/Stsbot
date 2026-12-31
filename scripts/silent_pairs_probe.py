"""Test a take/skip decision under new draws of the hidden information."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import torch
from sts_env import train_seed
from sts_env._native import EnvEpisode

from scripts.silent_forecast import CONFIG, DEFAULT_BATCH, Pilot, write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import PairRunner, card_names, fork, name, previous_map
from scripts.silent_pairs_fit import DATA, terminal
from scripts.verify_silent_pairs import Replay
from stsbot.a20.compare import mcnemar

SAMPLES = 918545


def winning_edit(row):
    """Precedence is fewer changes, then earlier decision. Exclude existing wins."""
    if not row["heart_killed"]:
        for kind in ("single", "double"):
            for root in row["branches"]:
                if root.get(kind, {}).get("heart_killed"):
                    return root["first"], kind


def public_groups(source):
    """Each seed where any public arm won, with all of its matched controls."""
    groups = {}
    for filename in ("wins.jsonl.gz", "other-lines.jsonl.gz"):
        for row in read(source / filename):
            group = groups.setdefault(row["index"], {})
            if row["variant"] in group:
                raise ValueError("Duplicate public trajectory")
            group[row["variant"]] = row
    for _, group in sorted(groups.items()):
        if (
            set(group) != {"combined", "single", "paired"}
            or len({r["game_seed"] for r in group.values()}) != 1
        ):
            raise ValueError("Incomplete public comparison")
        yield group


def public_interventions(source):
    """First disagreement of each winner/loser pairing, including between students."""
    replay = Replay()
    for group in public_groups(source):
        seen = set()
        for a, b in combinations(group.values(), 2):
            if a["heart_killed"] == b["heart_killed"]:
                continue
            t = next(i for i, (x, y) in enumerate(zip(a["actions"], b["actions"])) if x != y)
            if t in seen:
                continue
            seen.add(t)
            # They share the same public prefix. Only one changed the prior.
            (prior,) = [r for r in (a, b) if not any(c[0] == t for c in r.get("changes", []))]
            other = b if prior is a else a
            offers = replay.play(prior["game_seed"], prior["actions"], prior)
            offer = next(v for v in offers if v["step"] == t)
            if [t, offer["prior"], offer["other"]] not in other["changes"]:
                raise ValueError("Unmatched public intervention")
            yield prior, (offer, "lost" if prior["heart_killed"] else "gained")


def interventions(source, regressions=False):
    """Apply the same test to successes and to corrections that broke earlier wins."""
    if source.is_dir() and not regressions:
        yield from public_interventions(source)
        return
    if not regressions:
        for row in read(source):
            if edit := winning_edit(row):
                yield row, edit
        return
    rows = list(read(source))
    replay = Replay()
    seen = set()
    for base in rows:
        if base["variant"] != "combined" or not base["heart_killed"]:
            continue
        losses = [
            r
            for r in rows
            if r["game_seed"] == base["game_seed"]
            and r["variant"] in ("single", "paired")
            and not r["heart_killed"]
        ]
        if not losses:
            continue
        # Both students can make the same edit. Only count this public prefix once.
        (first,) = {tuple(r["changes"][0]) for r in losses}
        t, prior, other = first
        if base["index"] in seen or any(
            r["actions"][: t + 1] != base["actions"][:t] + [other] for r in losses
        ):
            raise ValueError("Unmatched previous win")
        seen.add(base["index"])
        public = replay.play(base["game_seed"], base["actions"], base)
        offer = next(o for o in public if o["step"] == t)
        if (offer["prior"], offer["other"]) != (prior, other):
            raise ValueError("Changed the original take/skip pair")
        yield base, (offer, "regression")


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


def next_offer(root):
    offer = root.get("second")
    if offer is None:
        return None
    return {
        "floor": offer["floor"],
        "cards": card_names(offer),
        "prior": name(offer, "prior"),
        "other": name(offer, "other"),
    }


def probe(pilot, row, draws, edit):
    offer, kind = edit
    runner = Probe(pilot, row, offer, draws)
    samples = [
        [[terminal(r[k]) for k in ("single", "double") if k in r] for r in trial["branches"]]
        for trial in runner.search()
    ]
    # Each side uses its own next offer. Compare the actor continuation and the
    # best available continuation separately. Never pick among different worlds.
    result = {
        "index": row["index"],
        "step": offer["step"],
        "floor": offer["floor"],
        "kind": kind,
        "prior": name(offer, "prior"),
        "other": name(offer, "other"),
        "draws": samples,
    }
    if kind == "manual":
        result["game_seed"] = row["game_seed"]
        result["offers"] = [
            [next_offer(root) for root in trial["branches"]] for trial in runner.rows
        ]
    return result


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
                **{k: v for k, v in record.items() if k not in ("draws", "offers")},
                "continuation": label,
                "draws": len(pairs),
                "target": floor if floor < 57 else "heart_killed",
                "original": before,
                "changed": after,
                "gained": gain,
                "lost": loss,
                "p": float(f"{mcnemar(gain, loss):.8g}"),
            }


def sample_file(directory, index, step, kind):
    suffix = f"-{step}" if kind in ("lost", "gained") else ""
    return directory / f"{index:05d}{suffix}.jsonl.gz"


def report(source, samples, output, draws, regressions=False):
    records, lines = [], []
    for row, (offer, kind) in interventions(source, regressions):
        (record,) = read(sample_file(samples, row["index"], offer["step"], kind))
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
        raise ValueError("No interventions")
    write_rows(output / "draws.jsonl.gz", records)
    with (output / "sensitivity.csv").open("w", encoding="utf8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=lines[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="Search file or a public evaluation directory")
    p.add_argument(
        "--regressions", action="store_true", help="Probe the first corrections on lost prior wins"
    )
    p.add_argument("--index", type=int, action="append")
    p.add_argument("--draws", type=int, default=512)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--report", type=Path, help="Summarize all completed samples into this directory"
    )
    args = p.parse_args()
    source = args.source or DATA / (
        "previous.jsonl.gz" if args.regressions else "search/wins.jsonl.gz"
    )
    if not 1 <= args.draws <= 4096:
        p.error("Expected 1 to 4096 draws")
    if args.report:
        if args.index:
            p.error("A sensitivity report includes every intervention")
        report(source, args.output_dir, args.report, args.draws, args.regressions)
        return
    torch.set_num_threads(1)
    pilot = Pilot(DEFAULT_BATCH, "combined")
    found = set()
    for row, edit in interventions(source, args.regressions):
        index = row["index"]
        if args.index and index not in args.index:
            continue
        result = probe(pilot, row, args.draws, edit)
        write_rows(sample_file(args.output_dir, index, result["step"], result["kind"]), [result])
        found.add(index)
        print(index, result["prior"], result["other"], args.draws, "draws", flush=True)
    if not found or (args.index and found != set(args.index)):
        raise ValueError("Missing intervention")


if __name__ == "__main__":
    main()
