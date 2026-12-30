"""Replay the three Silent A20H archives and report every paired seed."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts.ascension_replay import replay
from stsbot.a20.compare import mcnemar
from stsbot.cli import positive

BASELINES = ("control", "draft")
ARMS = (*BASELINES, "deck")
MILESTONES = ("act2_reached", "act2_clear", "act3_clear", "act4", "heart_reached", "heart_killed")


def triples(folder):
    """Require matching, contiguous evaluation starts, even across archive boundaries."""
    with ExitStack() as stack:
        streams = [
            stack.enter_context(gzip.open(folder / f"{arm}.jsonl.gz", "rt", encoding="utf8"))
            for arm in ARMS
        ]
        for i, lines in enumerate(zip(*streams, strict=True)):
            group = dict(zip(ARMS, map(json.loads, lines), strict=True))
            if not i:
                seed, start = group["control"]["seed"], group["control"]["index"]
            for arm, row in group.items():
                if (
                    row["character"] != "silent"
                    or row["ascension"] != 20
                    or row["variant"] != arm
                    or row["seed"] != seed
                    or row["index"] != start + i
                    or row["game_seed"] != group["control"]["game_seed"]
                    or row.get("split", "eval") != "eval"
                    or row.get("swap", False) != group["control"].get("swap", False)
                    or row["illegal_actions"]
                    or row["decisions"] != len(row["actions"])
                ):
                    raise ValueError(f"Inconsistent {arm} record at line {i + 1}")
            yield group


def first_difference(left, right):
    if left == right:
        return None
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right))
    )


def verify(group):
    deck = group["deck"]
    result = {key: deck[key] for key in ("seed", "index", "game_seed")}
    for arm, row in group.items():
        milestones = replay(row)
        result.update(
            {
                f"{arm}_steps": len(row["actions"]),
                f"{arm}_floor": row["floor"],
                f"{arm}_act2_reached": int(row["act"] >= 2),
                f"{arm}_act2_clear": int(row["act"] >= 3),
                **{f"{arm}_{name}": value for name, value in milestones.items()},
            }
        )
    edits = deck.get("deck_edits", [])
    previous = -1
    for edit in edits:
        step = edit["step"]
        if (
            type(step) is not int
            or not previous < step < len(deck["actions"])
            or type(edit["prior"]) is not int
            or type(edit["proposal"]) is not int
            or edit["prior"] == edit["proposal"]
            or edit["proposal"] != deck["actions"][step]
            or not isinstance(edit["reason"], str)
            or not edit["reason"].strip()
        ):
            raise ValueError(f"Invalid deck edit at index {deck['index']}, step {step}")
        previous = step
    result["deck_edits"] = len(edits)
    result["first_edit"] = edits[0]["step"] if edits else None
    result["first_reason"] = edits[0]["reason"] if edits else ""
    for arm in BASELINES:
        step = first_difference(group[arm]["actions"], deck["actions"])
        result[f"{arm}_first_difference"] = step
        result[f"{arm}_same_actions"] = int(step is None)
        result[f"{arm}_delta_floor"] = deck["floor"] - group[arm]["floor"]
    # Control and deck differ only by the new policy. Near ties in a batch can
    # move the first divergence earlier. Report such runs without excluding them.
    step = result["control_first_difference"]
    result["unmatched_first_difference"] = int(
        step is not None
        and (
            step != result["first_edit"]
            or step >= len(group["control"]["actions"])
            or edits[0]["prior"] != group["control"]["actions"][step]
        )
    )
    return result


def changes(deltas):
    improved = sum(d > 0 for d in deltas)
    regressed = sum(d < 0 for d in deltas)
    return {
        "improved": improved,
        "regressed": regressed,
        "p": float(f"{mcnemar(improved, regressed):.8g}"),
    }


def summarize(rows):
    if not rows:
        raise ValueError("Empty Silent deck archives")
    n = len(rows)
    report = {
        "seed": rows[0]["seed"],
        "start": rows[0]["index"],
        "pairs": n,
        "deck_edits": sum(r["deck_edits"] for r in rows),
        "edited_runs": sum(r["deck_edits"] > 0 for r in rows),
        "unmatched_first_differences": sum(r["unmatched_first_difference"] for r in rows),
    }
    for arm in ARMS:
        report[arm] = {
            "mean_floor": sum(r[f"{arm}_floor"] for r in rows) / n,
            **{k: sum(r[f"{arm}_{k}"] for r in rows) for k in ("steps", *MILESTONES)},
        }
    for arm in BASELINES:
        report[f"{arm}_vs_deck"] = {
            "same_actions": sum(r[f"{arm}_same_actions"] for r in rows),
            "floor": changes([r[f"{arm}_delta_floor"] for r in rows]),
            **{k: changes([r[f"deck_{k}"] - r[f"{arm}_{k}"] for r in rows]) for k in MILESTONES},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=positive, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups = triples(args.folder)
    if args.workers == 1:
        rows = list(map(verify, groups))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)
        ) as pool:
            rows = list(pool.map(verify, groups, chunksize=8))
    summary = json.dumps(summarize(rows), indent=2) + "\n"
    with (args.folder / "paired.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.folder / "summary.json").write_text(summary, encoding="utf8", newline="\n")
    print(summary, end="")


if __name__ == "__main__":
    main()
