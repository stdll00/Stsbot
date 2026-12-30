"""Compare A20H Silent --strategy --focus with and without --tactics.

With --deck compare tactics against tactics plus deck instead.
Accept every proposal, including boss prompts. Replay both new and cached games
before publishing paired.csv and complete, replayable sessions for later analysis.
Use a separate --cache directory when changing the policy implementation.
"""

import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from scripts.silent_copilot import advance, counts, initial, restore, save, token
from scripts.silent_copilot_policy import Policy
from scripts.silent_credit_eval import cleared
from stsbot.cli import positive, seed_value

ARMS = ("base", "tactics")


def play(seed, index, arm, cache):
    path = cache / arm / f"{seed}-{index}.json" if cache else None
    tactics, deck = arm in ("tactics", "deck"), arm == "deck"
    log = dict(initial(20, seed, index, focus=True, deck=deck), strategy=True)
    if tactics:
        log["tactics"] = True
    game = restore(log)
    policy = Policy(game, tactics=tactics, deck=deck)
    cached = path is not None and path.is_file()
    if cached:
        expected = {k: v for k, v in log.items() if not isinstance(v, list)}
        expected.update(
            model_id=policy.model_id,
            schema_hash=game.schema.schema_hash,
            static_digest=game.schema.static_digest,
        )
        log = json.loads(path.read_bytes())
        if (
            any(k not in log or log[k] != v for k, v in expected.items())
            or log.get("tactics", False) is not tactics
            or log.get("deck", False) is not deck
            or log.get("review_rewards")
            or "finishes" not in log
            or "outcome" not in log
        ):
            raise ValueError(f"Cache metadata mismatch or incomplete run: {path}")
    else:
        advance(game, log, policy)
        while "outcome" not in log:
            advance(game, log, policy, (token(log), "ok", "Matched baseline"))

    # restore validates the complete action stream, checkpoints and terminal stats.
    result = restore(log).result(0)
    if not cached and result != game.result(0):
        raise ValueError(f"Replay mismatch: {arm}/{seed}-{index}")
    stats = counts(log)
    if stats["overrides"] or any("control" in r for r in log["reviews"]):
        raise ValueError(f"Unexpected intervention: {arm}/{seed}-{index}")
    if path and not cached:
        save(path, log, None)

    # Preserve the full checkpoints. A review accepts the actual proposal, even
    # when the old wave7 recommendation in the pivot differs from that choice.
    reviews = log["reviews"]
    acrobatics = [
        (r["choice"], card["id"])
        for r in reviews
        for card in r.get("pivot", {}).get("candidates", [])
        if card["card"] == "Acrobatics"
    ]
    reviewed = {r["step"] for r in reviews}
    completed = sum(
        not any(i in reviewed for i in range(b["step"], b["step"] + len(b["forecast"]["line"])))
        and log["actions"][b["step"] : b["step"] + len(b["forecast"]["line"])]
        == b["forecast"]["line"]
        for b in log.get("blocks", [])
    )
    metrics = {
        "floor": result["floor"],
        "act2_reached": int(result["act"] >= 2),
        "act2_clear": int(result["act"] >= 3),
        "act3_clear": int(cleared(result)),
        "heart_killed": result["heart_killed"],
        "steps": stats["steps"],
        "forced": stats["forced"],
        "meaningful": stats["steps"] - stats["forced"],
        "reviews": stats["reviewed"],
        "finish_checks": stats["finish_checks"],
        "block_checks": stats.get("block_checks", 0),
        "blocks_completed": completed,
        "acrobatics_picks": sum(choice == card for choice, card in acrobatics),
        "discard_alerts": sum(r["reason"] == "discard_refund" for r in reviews),
    }
    if deck:
        metrics["deck_changes"] = stats["deck_changes"]
    return log, metrics


def pair(job, arms=ARMS):
    seed, index, cache = job
    records = {}
    row = {"seed": seed, "index": index}
    for arm in arms:
        record, metrics = play(seed, index, arm, cache)
        records[arm] = record
        row["game_seed"] = record["game_seed"]
        row.update({f"{arm}_{k}": v for k, v in metrics.items()})
    old, new = arms
    row["delta_floor"] = row[f"{new}_floor"] - row[f"{old}_floor"]
    row["same_actions"] = int(records[old]["actions"] == records[new]["actions"])
    return row, records


def summarize(rows, arms=ARMS):
    n = len(rows)
    report = {
        "seed": rows[0]["seed"],
        "pairs": n,
        "same_actions": sum(r["same_actions"] for r in rows),
        "higher": sum(r["delta_floor"] > 0 for r in rows),
        "lower": sum(r["delta_floor"] < 0 for r in rows),
        "mean_delta_floor": sum(r["delta_floor"] for r in rows) / n,
    }
    for arm in arms:
        totals = {
            k.removeprefix(f"{arm}_"): sum(r[k] for r in rows)
            for k in rows[0]
            if k.startswith(f"{arm}_")
        }
        totals["mean_floor"] = totals.pop("floor") / n
        if totals["meaningful"]:
            totals["review_pct"] = 100 * totals["reviews"] / totals["meaningful"]
        report[arm] = totals
    old, new = arms
    report["milestones"] = {}
    for key in ("act2_reached", "act2_clear", "act3_clear", "heart_killed"):
        deltas = [r[f"{new}_{key}"] - r[f"{old}_{key}"] for r in rows]
        report["milestones"][key] = {
            "improved": deltas.count(1),
            "regressed": deltas.count(-1),
        }
    return report


def write_results(output, pairs, arms=ARMS):
    rows = [row for row, _ in pairs]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for arm in arms:
        with gzip.GzipFile(output / f"{arm}.jsonl.gz", "wb", mtime=0) as f:
            for _, records in pairs:
                line = json.dumps(records[arm], sort_keys=True, separators=(",", ":"))
                f.write((line + "\n").encode())
    summary = json.dumps(summarize(rows, arms), indent=2) + "\n"
    (output / "summary.json").write_text(summary, encoding="utf-8", newline="\n")
    print(summary, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--count", type=positive, required=True)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--cache", type=Path, help="Read and save complete per-arm sessions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deck", action="store_true", help="Compare tactics with tactics + deck")
    args = parser.parse_args()
    arms = ("tactics", "deck") if args.deck else ARMS
    jobs = ((args.seed, i, args.cache) for i in range(args.count))
    pairs = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for i, result in enumerate(pool.map(partial(pair, arms=arms), jobs), 1):
            pairs.append(result)
            if i % 32 == 0:
                print(f"{i}/{args.count} pairs", file=sys.stderr, flush=True)
    write_results(args.output, pairs, arms)


if __name__ == "__main__":
    main()
