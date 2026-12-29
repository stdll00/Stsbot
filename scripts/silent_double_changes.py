"""Offline attribution on the two development panels. Never used to choose an action."""

import argparse
import csv
import gzip
import io
from collections import Counter
from itertools import pairwise
from pathlib import Path

import torch

from scripts.silent_double import FLOORS, ROOT, TRIALS, change_reason, seed_text
from scripts.silent_forecast import DEFAULT_BATCH, Pilot, Run, Runner
from scripts.silent_horizon_fit import read
from scripts.verify_silent_forecast import recordings, replay, validate
from stsbot.a20.review import describe


def stage(row):
    return (
        "heart_killed" if row["heart_killed"] else str(max(f for f in FLOORS if row["floor"] >= f))
    )


def intervention(row, event, job):
    """Keep decisions strictly before this point, then hand control back to the actor."""
    step = event["step"]
    return Run(
        job,
        int(row["game_seed"]),
        row["actions"][:step],
        [d for d in row["draft"] if d[0] < step],
        [d for d in row["forecasts"] if d["step"] < step],
    )


def compare_change(before, after, event):
    """The two actual continuations must share every move up to the intervention."""
    step = event["step"]
    a, b = before["actions"], after["actions"]
    if (
        not 0 <= step < min(len(a), len(b))
        or before["index"] != after["index"]
        or before["game_seed"] != after["game_seed"]
        or a[:step] != b[:step]
        or a[step] != event["choices"][0]
        or b[step] != event["choices"][event["pick"]]
    ):
        raise ValueError("Counterfactual does not branch at the logged move")
    return stage(before), stage(after)


@torch.inference_mode()
def attribute(parents, guarded):
    """Compare accepting the first k changes with accepting only k-1, for every k."""
    runner = Runner(Pilot(DEFAULT_BATCH, "combined"), TRIALS)
    jobs = []
    rows, names, middle = {}, {}, {}
    for old, new in zip(parents, guarded, strict=True):
        index = old["index"]
        if validate(old, old["seed"], index) != ("combined", False, TRIALS):
            raise ValueError("Expected a combined start")
        if validate(new, old["seed"], index) != ("guarded", False, TRIALS) or index in rows:
            raise ValueError("Expected paired guarded runs")
        changes = [e for e in new["forecasts"] if e["turn"] and e["pick"]]
        if not changes and old["actions"] != new["actions"]:
            raise ValueError("Unexplained change")
        rows[index] = old, new, changes
        for j, event in enumerate(changes):
            key = index, event["step"]
            run = intervention(new, event, len(jobs))
            episode = run.snapshot()
            obs = {k: v[0] for k, v in episode.observation().items()}
            prior, pick = event["choices"][0], event["choices"][event["pick"]]
            names[key] = describe(obs, prior), describe(obs, pick)
            # Zero and all interventions already have recorded outcomes.
            if j:
                jobs.append(key)
                runner.ready.append((episode, prior, run))
    for result in runner.play([]):
        key = jobs[result["index"]]
        # Only the guarded prefix contains forecasts. Audit those and the
        # complete action sequence without treating this as a new policy.
        result.update(index=key[0], variant="guarded", trials=TRIALS)
        middle[key] = result
    extra = list(middle.values())
    for i in range(0, len(extra), 96):
        replay(extra[i : i + 96], Counter())
    for index, (old, new, changes) in rows.items():
        if not changes:
            continue
        outcomes = [old, *(middle[index, e["step"]] for e in changes[1:]), new]
        for k, (e, (a, b)) in enumerate(zip(changes, pairwise(outcomes), strict=True), 1):
            yield (
                index,
                seed_text(old["game_seed"]),
                k,
                e["step"],
                e["floor"],
                e["turn"],
                change_reason(e),
                *names[index, e["step"]],
                *compare_change(a, b, e),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("evaluation", "validation"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/silent-double"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = args.output_dir / args.panel
    parents = read(ROOT / args.panel / "combined.jsonl.gz")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "index",
            "seed",
            "k",
            "step",
            "floor",
            "turn",
            "reason",
            "prior",
            "pick",
            "before",
            "after",
        ]
    )
    writer.writerows(attribute(parents, recordings([folder / "guarded"])))
    output = folder / "changes.csv.gz"
    output.write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))
    print(output)


if __name__ == "__main__":
    main()
