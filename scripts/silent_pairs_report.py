"""Keep hindsight discovery and unselected public-policy evaluation in separate reports."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.silent_forecast import DEFAULT_BATCH, Pilot, write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import TRAIN, PairRunner, retry, save_viewer
from scripts.silent_pairs_fit import DATA, terminal, training
from scripts.silent_pairs_play import fingerprint, load_policy
from scripts.verify_silent_forecast import METRICS, recordings, save_report
from scripts.verify_silent_pairs import Replay
from stsbot.a20.silent_pairs import recommend
from stsbot.cli import positive, seed_value


def best_lines(row):
    """A parent is one start, even if multiple edits win. Fewer edits break ties."""
    roots = row["branches"]
    single = max([row, *(r["single"] for r in roots)], key=terminal)
    pair = max([single, *(r["double"] for r in roots if "double" in r)], key=terminal)
    return row, single, pair


def search_summary(rows, winners, retries=None):
    totals = {name: Counter() for name in ("combined", "one_edit", "up_to_two_edits")}
    counts = Counter()
    for row in rows:
        result = best_lines(row)
        for counter, line in zip(totals.values(), result, strict=True):
            counter.update(dict(zip(METRICS, terminal(line)[1:], strict=True)))
        if result[-1]["heart_killed"]:
            winners.append(row)
        elif retries is not None and (later := retry(row)):
            retries.append((row, later))
        roots = row["branches"]
        counts.update(starts=1, offers=len(roots), trajectories=1)
        for j, root in enumerate(roots):
            before = roots[j + 1]["first"] if j + 1 < len(roots) else None
            after = root.get("second")
            counts["trajectories"] += 1 + int(bool(after))
            counts["grid_leaves"] += 2 + int(bool(after)) + int(bool(before))
            counts["single_wins"] += root["single"]["heart_killed"]
            if after:
                counts["second_offers"] += 1
                counts["double_wins"] += root["double"]["heart_killed"]
            if before and after:
                counts["full_grids"] += 1
                if any(before[k] != after[k] for k in ("names", "up")):
                    counts["changed_offer"] += 1
            elif before or after:
                counts["only_one_followup"] += 1
    return {"train_seed": TRAIN, "search": dict(counts), "best_per_seed": totals}


def retry_report(retries, output, viewer):
    """Keep outcome-selected Act III examples out of the fitted training table."""
    path = output / "retries.jsonl.gz"
    cached = {}
    if path.exists():
        for row in read(path):
            if row["index"] in cached:
                raise ValueError("Duplicate retry")
            cached[row["index"]] = row
    missing = []
    for _, later in retries:
        previous = cached.pop(later["index"], None)
        if previous is None:
            missing.append(later)
        else:
            branches = previous.pop("branches")
            if previous != later:
                raise ValueError("Retry changed its starting trajectory")
            later["branches"] = branches
    if cached:
        raise ValueError("Unexpected retry outside the search panel")
    if missing:
        PairRunner(Pilot(DEFAULT_BATCH, "combined"), missing).search()
    replay = Replay()
    sources = []
    counts = Counter()
    for parent, later in retries:
        replay.search(later)
        counts["starts"] += 1
        counts["two_edits_to_heart"] += int(later["original"] == "double")
        _, single, pair = best_lines(later)
        if pair["heart_killed"]:
            sources.append(parent)
            viewer.extend([parent, later])
            counts["wins"] += 1
            counts["needed_two_more_edits"] += int(not single["heart_killed"])
    counts["offers"] = replay.counts["offers"]
    counts["extra_trajectories"] = replay.counts["trajectories"] - len(retries)
    write_rows(path, (r for _, r in retries))
    write_rows(output / "retry-parents.jsonl.gz", sources)
    return dict(counts)


def check_changes(row, base, policy, replay):
    """The first action difference must be a recorded card edit of the shared prefix."""
    changes = row["changes"]
    if not changes:
        if row["actions"] != base["actions"]:
            raise ValueError(f"Unexplained divergence at index {row['index']}")
    else:
        t, old, new = changes[0]
        if (
            row["actions"][:t] != base["actions"][:t]
            or base["actions"][t] != old
            or row["actions"][t] != new
            or new == old
        ):
            raise ValueError(f"Different prefix at index {row['index']}")
    if replay is None:
        return
    public = replay.play(row["game_seed"], row["actions"], row)
    changes_at = {t: old for t, old, _ in changes}
    expected = []
    for offer in public:
        t = offer["step"]
        old = changes_at.get(t, row["actions"][t])
        pick = recommend(offer, old, policy)
        if pick != row["actions"][t]:
            raise ValueError(f"Reward correction differs at step {t}")
        if pick != old:
            expected.append([t, old, pick])
    if changes != expected:
        raise ValueError("Unexpected or missing corrections")


def evaluate(directory, data, seed, games, output, replay):
    modes = ("combined", "single", "paired")
    policies = {m: load_policy(data, m) for m in modes[1:]}
    hashes = {m: fingerprint(p) for m, p in policies.items()}
    values = {m: np.empty((games, len(METRICS)), bool) for m in modes}
    changes = {m: Counter() for m in modes}
    winners, controls = [], []
    streams = [recordings([directory / m]) for m in modes]
    for i, *panel in zip(range(games), *streams, strict=True):
        game = str(eval_seed(seed, i))
        for mode, row in zip(modes, panel, strict=True):
            if (
                row["variant"] != mode
                or row["game_seed"] != game
                or row["index"] != i
                or row["split"] != "eval"
                or row["seed"] != seed
                or row["trials"] != 4
                or row["swap"]
                or row["ascension"] != 20
                or row["start_floor"]
                or row["illegal_actions"]
                or row["decisions"] != len(row["actions"])
                or row.get("policy") != hashes.get(mode)
            ):
                raise ValueError(f"Unexpected {mode} configuration or seed at {i}")
            if mode in policies:
                check_changes(row, panel[0], policies[mode], replay)
                changes[mode].update(
                    edits=len(row["changes"]), changed_games=int(bool(row["changes"]))
                )
            elif replay:
                replay.play(game, row["actions"], row, offers=False)
            values[mode][i] = terminal(row)[1:]
        if any(r["heart_killed"] for r in panel):
            for row in panel:
                (winners if row["heart_killed"] else controls).append(row)
        if (i + 1) % 4096 == 0:
            print(i + 1, "paired starts", flush=True)
    arms = {}
    for mode, matrix in values.items():
        arms[mode] = {
            "counts": dict(zip(METRICS, matrix.sum(0).tolist(), strict=True)),
            "wins": np.flatnonzero(matrix[:, -1]).tolist(),
            **changes[mode],
        }
        if mode in hashes:
            arms[mode]["policy"] = hashes[mode]
    write_rows(output / "other-lines.jsonl.gz", controls)
    save_report(output, seed, 0, games, arms, values, winners)
    return arms


def check_splits(games, seed):
    from sts_env import train_seed

    training_seeds = {int(train_seed(TRAIN, i, 0)) for i in range(32768)}
    development = {int(eval_seed(918541, i)) for i in range(32768)}
    evaluated = {int(eval_seed(seed, i)) for i in range(games)}
    groups = [training_seeds, evaluated]
    if seed != 918541:
        groups.append(development)
    if len(evaluated) != games or any(a & b for a, b in combinations(groups, 2)):
        raise ValueError("Overlapping game seeds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("search", "evaluate"))
    p.add_argument("directory", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--games", type=positive, required=True)
    p.add_argument("--seed", type=seed_value, default=918542)
    p.add_argument("--replay", action="store_true", help="Replay all real trajectories")
    p.add_argument(
        "--retry", action="store_true", help="Search only new Heart losses a second time"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "search":
        winners = []
        retries = [] if args.retry else None
        report = search_summary(training(args.directory, args.games), winners, retries)
        if args.replay:
            replay = Replay()
            for row in training(args.directory, args.games):
                replay.search(row)
        write_rows(args.output / "wins.jsonl.gz", winners)
        viewer = [*read(args.data / "example.jsonl.gz"), *winners]
        if args.retry:
            report["retry"] = retry_report(retries, args.output, viewer)
        save_viewer(args.output / "index.html", viewer)
        (args.output / "summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    else:
        if args.retry:
            p.error("Retrying an observed loss is restricted to the offline search")
        check_splits(args.games, args.seed)
        report = evaluate(
            args.directory,
            args.data,
            args.seed,
            args.games,
            args.output,
            Replay() if args.replay else None,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
