"""Keep hindsight discovery and unselected public-policy evaluation in separate reports."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations, islice
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.silent_double import observe_boss
from scripts.silent_forecast import DEFAULT_BATCH, Pilot, write_rows
from scripts.silent_horizon_fit import read
from scripts.silent_pairs import (
    RESULT,
    TRAIN,
    PairRunner,
    name,
    retry,
    save_viewer,
    seed_text,
    select_offer,
)
from scripts.silent_pairs_fit import DATA, terminal, training
from scripts.silent_pairs_play import PublicRunner, fingerprint, load_policy
from scripts.silent_pairs_probe import outcomes, probe, public_groups, winning_edit
from scripts.verify_silent_forecast import METRICS, recordings, save_report, verify
from scripts.verify_silent_pairs import Replay
from stsbot.a20.silent_pairs import recommend
from stsbot.cli import positive, seed_value


def best_lines(row):
    """A parent is one start, even if multiple edits win. Fewer edits break ties."""
    roots = row["branches"]
    single = max([row, *(r["single"] for r in roots)], key=terminal)
    pair = max([single, *(r["double"] for r in roots if "double" in r)], key=terminal)
    return row, single, pair


def reversal(row, j):
    """A strict change of preference for the first action, using both follow-ups."""
    roots = row["branches"]
    root = roots[j]
    base, changed = row["floor"], root["single"]["floor"]
    with_prior = max(base, roots[j + 1]["single"]["floor"])
    with_change = max(changed, root["double"]["floor"])
    return (changed - base) * (with_change - with_prior) < 0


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
                flipped = reversal(row, j)
                counts["reversed_first"] += int(flipped)
                if any(before[k] != after[k] for k in ("names", "up")):
                    counts["changed_offer"] += 1
                elif flipped:
                    counts["reversed_same_offer"] += 1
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


def public_examples(rows, policies, path, *, play=False):
    """Compare a local two-choice intervention with actual play from Neow on the same seed."""
    starts = {seed_text(r["game_seed"]): int(r["game_seed"]) for r in rows}
    if play:
        pilot = Pilot(12, "combined")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["game", "mode", "floor", "heart_killed", "hp", "edits"])
            for game, seed in starts.items():
                results = PublicRunner(pilot, policies).games([(0, seed)])
                for m, (r,) in results.items():
                    writer.writerow(
                        [game, m, r["floor"], r["heart_killed"], r["hp"], len(r.get("changes", []))]
                    )
    records = {game: {} for game in starts}
    with path.open(encoding="utf8") as stream:
        for item in csv.DictReader(stream):
            game, mode = item.pop("game"), item.pop("mode")
            if game not in records or mode not in policies or mode in records[game]:
                raise ValueError("Unexpected or duplicate public example")
            values = {k: int(v) for k, v in item.items()}
            if values["heart_killed"] != int(values["floor"] == 57):
                raise ValueError("Invalid public example ending")
            records[game][mode] = values
    if any(r.keys() != policies.keys() for r in records.values()):
        raise ValueError("Incomplete public examples")
    return records


def public_swings(directory):
    """The complete set of gained and lost wins of the primary public comparison."""
    for group in public_groups(directory):
        base, paired = group["combined"], group["paired"]
        if base["heart_killed"] != paired["heart_killed"]:
            yield base, paired


def explore_swings(directory, path):
    """Post-hoc search only. Preserve the eval split and the original unselected outcome."""
    pairs = list(public_swings(directory))
    if pairs:
        PairRunner(Pilot(DEFAULT_BATCH, "combined"), [r for r, _ in pairs]).search()
    replay = Replay()
    for base, paired in pairs:
        replay.search(base)
        t, old, new = paired["changes"][0]
        root = next(b for b in base["branches"] if b["first"]["step"] == t)
        if (old, new) != (root["first"]["prior"], root["first"]["other"]):
            raise ValueError("Different first correction")
        if len(paired["changes"]) == 1 and any(root["single"][k] != paired[k] for k in RESULT):
            raise ValueError("Single correction did not reproduce the public ending")
    write_rows(path, (r for r, _ in pairs))


def sensitivity(record):
    result = {"step": record["step"], "draws": len(record["draws"])}
    if "offers" in record:
        result["stage"] = next(f for f in (17, 34, 50) if f > record["floor"])
        worlds = []
        for offers, outcomes_by_side in zip(record["offers"], record["draws"], strict=True):
            if len(offers) != 2:
                raise ValueError("Expected a shared draw with two first choices")
            world = []
            for offer, endings in zip(offers, outcomes_by_side, strict=True):
                if len(endings) != 1 + int(offer is not None):
                    raise ValueError("Missing or unexpected second decision")
                world.append({"offer": offer, "floors": [end[0] for end in endings]})
            worlds.append(world)
        result["worlds"] = worlds
    for stats in outcomes(record):
        if stats["target"] in (result.get("stage"), 56, "heart_killed"):
            key = f"{stats['continuation']}_{stats['target']}"
            result[key] = [stats["original"], stats["changed"]]
    return result


def sample_game(row, offer, draws, output):
    """A user-chosen decision, independent of whether either choice won on this seed."""
    record = probe(Pilot(DEFAULT_BATCH, "combined"), row, draws, (offer, "manual"))
    path = output / f"{seed_text(row['game_seed'])}-step{offer['step']}.html"
    write_rows(path.with_suffix(".jsonl.gz"), [record])
    policies = {"combined": None, **{m: load_policy(DATA, m) for m in ("single", "paired")}}
    plays = public_examples([row], policies, path.with_suffix(".csv"), play=True)
    samples = {(row["game_seed"], False): sensitivity(record)}
    save_viewer(path, [row], samples, policies=policies, plays=plays)
    print(draws, "paired draws at step", offer["step"], "saved to", path)


def sampled_viewer(data, output, play=False):
    """Rebuild the standalone comparison from the small archived examples and draws."""
    search = data / "search"
    rows = list(read(data / "example.jsonl.gz"))
    parents = {r["index"]: r for r in read(search / "retry-parents.jsonl.gz")}
    samples = {}
    preview = data / "preview.jsonl.gz"
    if preview.exists():
        (record,) = read(preview)
        (example,) = rows
        offer = select_offer(example, step=record["step"])
        if (
            record["kind"] != "manual"
            or record["game_seed"] != example["game_seed"]
            or record["index"] != example["index"]
            or record["floor"] != offer["floor"]
            or any(record[k] != name(offer, k) for k in ("prior", "other"))
        ):
            raise ValueError("Mismatched sampled card offers")
        samples[example["game_seed"], False] = sensitivity(record)
    for late, source, draws in (
        (False, "wins.jsonl.gz", search),
        (True, "retries.jsonl.gz", data / "retry"),
    ):
        records = {r["index"]: r for r in read(draws / "draws.jsonl.gz")}
        for row in read(search / source):
            edit = winning_edit(row)
            if late:
                if not edit:
                    continue
                rows.append(parents.pop(row["index"]))
            rows.append(row)
            if edit:
                record = records.pop(row["index"])
                if record["step"] != edit[0]["step"] or record["kind"] != edit[1]:
                    raise ValueError("Different winning intervention")
                samples[row["game_seed"], late] = sensitivity(record)
        if records:
            raise ValueError("Unmatched resampled intervention")
    if parents:
        raise ValueError("Unmatched retry prefix")
    evaluation = data / "evaluation"
    examples = evaluation / "examples.jsonl.gz"
    if examples.exists():
        draws = {(r["index"], r["step"]): r for r in read(evaluation / "draws.jsonl.gz")}
        for row, (base, paired) in zip(read(examples), public_swings(evaluation), strict=True):
            if {k: v for k, v in row.items() if k != "branches"} != base:
                raise ValueError("Unexpected public example")
            t = paired["changes"][0][0]
            record = draws[row["index"], t]
            row["public_case"] = record["kind"]
            samples[row["game_seed"], False] = sensitivity(record)
            rows.append(row)
    policies = {"combined": None, **{m: load_policy(data, m) for m in ("single", "paired")}}
    path = output.with_suffix(".csv") if play else search / "public.csv"
    plays = public_examples(rows, policies, path, play=play)
    save_viewer(output, rows, samples, policies=policies, plays=plays)


def check_changes(row, base, policy, replay):
    """The first action difference must be a recorded card edit of the shared prefix."""
    changes = row["changes"]
    previous = -1
    for t, old, new in changes:
        if (
            type(t) is not int
            or not previous < t < len(row["actions"])
            or new == old
            or row["actions"][t] != new
        ):
            raise ValueError("Invalid or repeated correction")
        previous = t
    if not changes:
        if row["actions"] != base["actions"]:
            raise ValueError(f"Unexplained divergence at index {row['index']}")
    else:
        t, old, _ = changes[0]
        if (
            t >= len(base["actions"])
            or row["actions"][:t] != base["actions"][:t]
            or base["actions"][t] != old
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


def late_ending(row, schema):
    """Keep both boss entrances and the exact ending, including caps and missing keys."""
    trace = observe_boss(schema, row)
    ending = {
        k: row[k]
        for k in (
            "index",
            "variant",
            "floor",
            "act",
            "outcome",
            "keys",
            "last_encounter",
            "heart_killed",
        )
    }
    return dict(ending, first=trace[50], second=trace.get(51))


def evaluate(directory, data, seed, games, output, replay, rewards=None):
    modes = ("combined", "single", "paired")
    policies = {m: load_policy(data, m) for m in modes[1:]}
    hashes = {m: fingerprint(p) for m, p in policies.items()}
    values = {m: np.empty((games, len(METRICS)), bool) for m in modes}
    changes = {m: Counter() for m in modes}
    winners, controls, late = [], [], []
    schema = (replay or Replay()).schema
    streams = [recordings([directory / m]) for m in modes]
    if rewards:
        # The online search is expensive. Match its entire panel to a fixed prefix
        # of the three larger panels. Never choose games by the outcome.
        arm, reward_values = verify([rewards], seed, 0, games, winners)
        if arm["variant"] != "rewards" or arm["trials"] != 4 or arm["swap"]:
            raise ValueError("Expected the four-draw public card planner")
        streams = [islice(stream, games) for stream in streams]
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
            if row["floor"] >= 50:
                late.append(late_ending(row, schema))
        if any(r["heart_killed"] for r in panel) or (rewards and reward_values[i, -1]):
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
    if rewards:
        arms["rewards"], values["rewards"] = arm, reward_values
        won = {r["index"] for r in winners}
        for r in recordings([rewards]):
            if r["index"] in won and not r["heart_killed"]:
                controls.append(r)
            if r["floor"] >= 50:
                late.append(late_ending(r, schema))
    write_rows(output / "late.jsonl.gz", late)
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
    p.add_argument("command", choices=("search", "evaluate", "viewer", "examples"))
    p.add_argument("directory", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--games", type=positive)
    p.add_argument("--seed", type=seed_value, default=918542)
    p.add_argument("--replay", action="store_true", help="Replay all real trajectories")
    p.add_argument(
        "--play-examples",
        action="store_true",
        help="Play the viewer seeds from Neow and save a CSV next to the HTML",
    )
    p.add_argument(
        "--rewards",
        type=Path,
        help="Also verify the public rewards planner and compare its full panel to this prefix",
    )
    p.add_argument(
        "--retry", action="store_true", help="Search only new Heart losses a second time"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "viewer":
        sampled_viewer(args.directory, args.output, args.play_examples)
        return
    if args.play_examples:
        p.error("--play-examples is only available for the viewer")
    if args.command == "examples":
        explore_swings(args.directory, args.output)
        return
    if not args.games:
        p.error("Specify the unselected panel size with --games")
    if args.command == "search":
        if args.rewards:
            p.error("The online rewards planner is evaluated on fresh games only")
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
            args.rewards,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
