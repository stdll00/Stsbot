"""Replay consecutive A20H panels, audit their forecasts, and compare matched starts."""

import argparse
import gzip
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed

from scripts.silent_forecast import (
    DATA,
    DRAFT,
    HEART,
    ROUTE,
    VARIANTS,
    Pilot,
    Run,
    Runner,
    play,
    write_rows,
)
from scripts.silent_horizon_fit import read
from scripts.watcher_archive import trace
from stsbot.a20 import silent_rewards
from stsbot.a20.compare import mcnemar
from stsbot.a20.environment import Runs
from stsbot.a20.heart import terminal_result
from stsbot.a20.silent_forecast import MAX_CHOICES, DoubleBoss, Forecast
from stsbot.a20.tactics import CARDS
from stsbot.cli import positive, seed_value

STAGES = (17, 33, 34, 50, 51, 55, 56)
METRICS = (*[str(f) for f in STAGES], "heart_killed")
CARD_NAMES = frozenset(CARDS[1:])


def check_reward(d, entry, trials):
    """Recount the paired draws and the action from their logged outcomes."""
    n = d.draws(trials)
    first = min(2, n)
    lines = entry["results"]
    if (
        entry["floor"] != d.floor
        or entry["prior"] != d.prior
        or entry["cards"] != list(d.cards)
        or entry["choices"] != list(d.actions)
        or len(lines) != len(d.actions)
    ):
        raise ValueError("Mismatched card offer")
    for branch in lines:
        if not first <= len(branch) <= n:
            raise ValueError("Missing reward draws")
        for r in branch:
            floor, clear, hp, pots = (r[k] for k in ("floor", "clear", "hp", "potions"))
            if (
                not all(type(v) is int for v in (floor, clear, hp, pots))
                or not d.floor <= floor <= 57
                or clear not in (0, 1)
                or not 0 <= pots <= 5
                or (clear and (hp <= 0 or floor < d.target))
                or (not clear and (hp or pots))
            ):
                raise ValueError("Invalid reward continuation")
            last = d.floor
            for f, cards, pick in r["offers"]:
                if (
                    type(f) is not int
                    or not last <= f <= floor
                    or not isinstance(cards, list)
                    or not cards
                    or type(pick) is not int
                    or not 0 <= pick < len(cards)
                    or any(
                        not isinstance(c, str) or (c != "SKIP" and c.rstrip("+") not in CARD_NAMES)
                        for c in cards
                    )
                ):
                    raise ValueError("Invalid future card offer")
                last = f
    keep = d.shortlist(lines, first)
    for k, branch in enumerate(lines):
        if len(branch) != (n if len(keep) > 1 and k in keep else first):
            raise ValueError("Unexpected reward pruning")
    if type(entry["pick"]) is not int or entry["pick"] != d.select(lines, trials):
        raise ValueError("Reward choice does not follow the logged draws")


def compare_offers(entries, counts):
    """Ex post only. Compare the first draw, never the luckiest forecast in hindsight."""
    for i, entry in enumerate(entries):
        draws = entry["results"][entry["pick"]]
        predicted = draws[0]["offers"]
        counts["next_predicted"] += bool(predicted)
        if i + 1 == len(entries):
            continue
        actual = entries[i + 1]
        if actual["floor"] > entry["floor"] + silent_rewards.HORIZON:
            continue
        counts["next_observed"] += 1
        same_cards = bool(predicted) and predicted[0][1] == actual["cards"]
        counts["next_cards_match"] += int(same_cards)
        counts["next_match"] += int(same_cards and predicted[0][0] == actual["floor"])


def audit_rewards(view, obs, moves, active, logged, rows, counts):
    """Require a record at every eligible real reward. Return the pre-search proposals."""
    screen = obs["scalars"][:, view.s["decision_kind"]] == view.reward
    proposals = {}
    for i in np.flatnonzero(active & screen):
        entry = logged.get(i)
        prior = int(moves[i])
        if entry is not None:
            k = entry["prior"]
            if type(k) is not int or not 0 <= k < len(entry["choices"]):
                raise ValueError("Invalid original reward action")
            prior = entry["choices"][k]
        row = rows[i]
        d = silent_rewards.decision(obs, i, view, prior, mode=row["variant"])
        if d is None:
            continue
        if entry is None:
            raise ValueError("Missing card lookahead")
        check_reward(d, entry, row["trials"])
        if moves[i] != d.actions[entry["pick"]]:
            raise ValueError("Actual reward does not match the recorded pick")
        proposals[i] = prior
        counts["reward"] += 1
        counts["reward_changed"] += int(prior != moves[i])
        counts["reward_budget"] += len(d.actions) * d.draws(row["trials"])
        counts["reward_samples"] += sum(map(len, entry["results"]))
        counts["future_offers"] += sum(
            len(r["offers"]) for branch in entry["results"] for r in branch
        )
    if proposals.keys() != logged.keys():
        raise ValueError("Misplaced card lookahead")
    return proposals


def check_panel(d, trials, lines):
    """Recompute the screen and pick from logged samples, never padding a pruned line."""
    size = d.screen_size(trials)
    if len(lines) != len(d.actions) or not 2 <= len(lines) <= MAX_CHOICES:
        raise ValueError("Unpaired actions")
    for i, line in enumerate(lines):
        if d.guarded and i and not line:
            continue
        if not size <= len(line) <= trials:
            raise ValueError("Missing samples")
        for sample in line:
            if len(sample) != d.columns or not all(type(v) is int and v >= 0 for v in sample):
                raise ValueError("Invalid forecast result")
            won, hp = sample[:2]
            if won not in (0, 1) or (not won and hp):
                raise ValueError("Invalid forecast result")
            if isinstance(d, DoubleBoss):
                entry_hp, entry_potions = sample[3:]
                if entry_potions > 5 or (not entry_hp and (won or entry_potions)):
                    raise ValueError("Invalid second boss entry")
    if d.guarded and any(x[0] for x in lines[0][:size]):
        if len(lines[0]) != size or any(lines[1:]):
            raise ValueError("Unexpected search after an actor win")
        return 0
    if not all(lines):
        raise ValueError("Missing challenger samples")
    keep = d.survivors(np.array([line[:size] for line in lines]), trials)
    for i, line in enumerate(lines):
        full = i in keep and len(keep) > 1
        if len(line) != (trials if full else size):
            raise ValueError("Unexpected pruning")
    if len(keep) == 1:
        return 0
    return keep[d.select(np.array([lines[k] for k in keep]))]


def audit(plan, obs, i, m, entry, row, counts):
    choices = entry["choices"]
    if not choices or not all(
        type(a) is int and 0 <= a < obs["mask"].shape[1] and obs["mask"][i, a] for a in choices
    ):
        raise ValueError("Invalid forecast actions")
    d = plan.decision(
        obs,
        i,
        choices[0],
        choices[1:],
        None,
        route=row["variant"] in ROUTE,
        battle=row["variant"] == "forecast",
        boss_mode=row["variant"],
    )
    if (
        not d
        or list(d.actions) != choices
        or d.floor != entry["floor"]
        or d.turn != entry["turn"]
        or d.hp_sensitive != entry["hp_sensitive"]
    ):
        raise ValueError("Forecast does not match the public decision")
    pick = check_panel(d, row["trials"], entry["results"])
    if pick != entry["pick"] or m != d.actions[pick]:
        raise ValueError("Forecast pick mismatch")
    name = "battle" if d.turn else "route"
    counts[name] += 1
    counts[name + "_changed"] += int(pick != 0)
    counts["budget"] += row["trials"] * len(choices)
    counts["samples"] += sum(map(len, entry["results"]))


def heart_log(row, events, index, counts):
    previous = 0
    for entry in row.get("heart_search", []):
        wins, nodes = entry["wins"], entry["nodes"]
        deep = row["variant"] == "beam" or wins == 0
        if (
            row["variant"] not in HEART
            or type(entry["step"]) is not int
            or not 0 <= entry["step"] < len(row["actions"])
            or type(entry["turn"]) is not int
            or entry["turn"] <= previous
            or (row["variant"] == "beam" and wins is not None)
            or (wins is not None and (type(wins) is not int or not 0 <= wins <= row["trials"]))
            or type(nodes) is not int
            or nodes < 0
            or (not deep and nodes)
        ):
            raise ValueError("Unexpected Heart search")
        previous = entry["turn"]
        events[entry["step"]].append((index, previous))
        counts["heart_nodes"] += nodes
        counts["heart_screened"] += int(wins is not None)
        counts["heart_deep"] += int(deep)


def replay(rows, counts):
    """Run every action in the original game. Check results against the terminal ring."""
    game = Runs(len(rows), 2026, [int(r["game_seed"]) for r in rows], "silent")
    values = json.loads((DATA / "draft.json").read_text(encoding="utf8"))["values"]
    plan = Forecast(game.schema, values)
    forecasts, draft, heart = defaultdict(list), defaultdict(list), defaultdict(list)
    rewards = defaultdict(dict)
    planning = np.array([r["variant"] in silent_rewards.MODES for r in rows])
    has_rewards = bool(planning.any())
    players = [i for i, r in enumerate(rows) if r["variant"] in HEART and r["floor"] >= 56]
    last_turn = dict.fromkeys(players, 0)
    lengths = np.array([len(r["actions"]) for r in rows])
    if (lengths <= 0).any() or (lengths > 3000).any():
        raise ValueError("Bad run length")
    actions = np.zeros((int(lengths.max()), len(rows)), dtype=np.int32)
    for i, r in enumerate(rows):
        actions[: lengths[i], i] = r["actions"]
        previous = -1
        for entry in r.get("rewards", []):
            t = entry["step"]
            if not planning[i] or type(t) is not int or not previous < t < lengths[i]:
                raise ValueError("Duplicate or unexpected card lookahead")
            rewards[t][i] = entry
            previous = t
        seen = set()
        for e in r["forecasts"]:
            point = e["floor"], e["turn"]
            if not 0 <= e["step"] < lengths[i] or point in seen:
                raise ValueError("Duplicate or misplaced forecast")
            forecasts[e["step"]].append((i, e))
            seen.add(point)
        edits = r["draft"]
        if edits and r["variant"] not in DRAFT:
            raise ValueError("Unexpected draft changes")
        heart_log(r, heart, i, counts)
        if len({a[0] for a in edits}) != len(edits):
            raise ValueError("Repeated draft change")
        for t, old, new in edits:
            if not 0 <= t < lengths[i] or not 0 <= old < game.observe()["mask"].shape[1]:
                raise ValueError("Invalid draft step")
            draft[t].append((i, old, new))
    for t, moves in enumerate(actions):
        obs = game.observe()
        inactive = lengths <= t
        moves[inactive] = obs["mask"][inactive].argmax(1)
        for i, e in forecasts.get(t, ()):
            audit(plan, obs, i, moves[i], e, rows[i], counts)
        expected = []
        for i in players:
            st = obs["scalars"][i]
            turn = int(st[plan.s["turn"]])
            if (
                not inactive[i]
                and st[plan.s["floor"]] == 56
                and turn != last_turn[i]
                and not st[plan.s["obs_overflow"]]
                and obs["mask"][i].sum() > 1
            ):
                expected.append((i, turn))
                last_turn[i] = turn
        if expected != heart.get(t, []):
            raise ValueError("Missing or misplaced Heart search")
        proposals = {}
        if has_rewards:
            proposals = audit_rewards(
                plan.rewards, obs, moves, planning & ~inactive, rewards.get(t, {}), rows, counts
            )
        for i, old, new in draft.get(t, ()):
            if (
                proposals.get(i, moves[i]) != new
                or new == old
                or not obs["mask"][i, old]
                or plan.draft(obs, i, old) != new
            ):
                raise ValueError("Invalid draft change")
            counts["draft_changed"] += 1
        step = game.step(moves)
        ended = lengths == t + 1
        if not np.array_equal((step["terminated"] > 0) & ~inactive, ended):
            raise ValueError("Unexpected terminal step")
        for i in np.flatnonzero(ended):
            actual = terminal_result(game, i, obs["scalars"][i], step)
            if any(rows[i][k] != v for k, v in actual.items()):
                raise ValueError(f"Replay mismatch at index {rows[i]['index']}")
            if planning[i]:
                compare_offers(rows[i].get("rewards", []), counts)


def validate(row, seed, index):
    if (
        row["index"] != index
        or row["split"] != "eval"
        or row["seed"] != seed
        or row["game_seed"] != str(eval_seed(seed, index))
        or row["variant"] not in VARIANTS
        or row["ascension"] != 20
        or row["start_floor"]
        or row["illegal_actions"]
        or not 2 <= row["trials"] <= 16
        or type(row["swap"]) is not bool
    ):
        raise ValueError(f"Invalid or unpaired A20H start at index {index}")
    return row["variant"], row["swap"], row["trials"]


def recordings(paths):
    for path in paths:
        if path.is_dir():
            parts = sorted(path.glob("*.jsonl.gz"), key=lambda p: int(p.name.split(".", 1)[0]))
            if not parts:
                raise ValueError(f"No evaluation shards in {path}")
            for part in parts:
                yield from read(part)
        else:
            yield from read(path)


def verify(paths, seed, start, games, winners, entrances=None):
    counts = Counter()
    metrics = []
    config = None
    rows = recordings(paths)
    while chunk := list(itertools.islice(rows, 1024)):
        for row in chunk:
            current = validate(row, seed, start + len(metrics))
            if config and config != current:
                raise ValueError("Mixed policies")
            config = current
            metrics.append([*(row["floor"] >= f for f in STAGES), bool(row["heart_killed"])])
            if row["heart_killed"]:
                winners.append(row)
            if entrances is not None and row["floor"] >= 56:
                entrances.append(row)
        # Group similar lengths to minimize work in inactive slots.
        chunk.sort(key=lambda r: r["decisions"])
        for j in range(0, len(chunk), 128):
            replay(chunk[j : j + 128], counts)
    if len(metrics) != games:
        raise ValueError("Incomplete evaluation panel")
    values = np.array(metrics, dtype=bool)
    variant, swap, trials = config
    summary = {
        "variant": variant,
        "swap": swap,
        "trials": trials,
        "counts": dict(zip(METRICS, values.sum(0).tolist(), strict=True)),
        "search": dict(sorted(counts.items())),
        "wins": (np.flatnonzero(values[:, -1]) + start).tolist(),
    }
    return summary, values


@torch.inference_mode()
def play_hearts(entrances, trials, swap):
    """Resume just before drawing the first hand. No later action enters the player."""
    if not entrances:
        return []
    pilot = Pilot(min(16, len(entrances)), "heart", swap=swap)
    runner = Runner(pilot, trials)
    for row in entrances:
        seed = int(row["game_seed"])
        actions = row["actions"]
        entry = trace(pilot.game.schema, seed, actions, character="silent")
        if entry is None or not entry[0]:
            raise ValueError("Missing Heart entrance")
        step = entry[0] - 1
        run = Run(row["index"], seed, actions[:step], row["draft"], row["forecasts"])
        runner.ready.append((run.snapshot(), actions[step], run))
    return sorted(runner.play([]), key=lambda r: r["index"])


def probe_heart(arm, values, entrances, seed, start):
    """Change only Heart play, keeping all earlier failures in the paired denominator."""
    indices = np.flatnonzero(values[:, -2]) + start
    if arm["variant"] != "combined" or [r["index"] for r in entrances] != indices.tolist():
        raise ValueError("Expected all combined Heart entrances in order")
    trials, swap = arm["trials"], arm["swap"]
    for index, row in zip(indices, entrances, strict=True):
        if validate(row, seed, index) != ("combined", swap, trials):
            raise ValueError("Mismatched Heart source")
    rows = play_hearts(entrances, trials, swap)
    after = values.copy()
    for index, row in zip(indices, rows, strict=True):
        row.update(variant="heart", seed=seed, split="eval", trials=trials, swap=swap)
        validate(row, seed, index)
        if row["floor"] < 56:
            raise ValueError("Changed pre-Heart outcome")
        after[index - start, -1] = bool(row["heart_killed"])
    costs = Counter()
    for i in range(0, len(rows), 64):
        replay(rows[i : i + 64], costs)
    result = dict(
        arm,
        variant="heart",
        counts=dict(zip(METRICS, after.sum(0).tolist(), strict=True)),
        search={**arm["search"], **{k: v for k, v in costs.items() if k.startswith("heart_")}},
        wins=(np.flatnonzero(after[:, -1]) + start).tolist(),
    )
    return result, after, rows


def compare(before, after, metrics=METRICS):
    if before.shape != after.shape:
        raise ValueError("Unpaired inputs")
    gains = (~before & after).sum(0).tolist()
    losses = (before & ~after).sum(0).tolist()
    return {
        name: {"gain": a, "loss": b, "p": float(f"{mcnemar(a, b):.8g}")}
        for name, a, b in zip(metrics, gains, losses, strict=True)
    }


def save_report(output, seed, start, games, arms, results, winners, *, metrics=METRICS):
    """Store enough per-start information to recount every paired comparison."""
    output.mkdir(parents=True, exist_ok=True)
    stages = np.array(["0", *metrics])
    columns = []
    for name in arms:
        matrix = results[name]
        if matrix.shape != (games, len(metrics)) or (matrix[:, 1:] & ~matrix[:, :-1]).any():
            raise ValueError(f"Inconsistent milestones for {name}")
        columns.append(stages[matrix.sum(axis=1)])
    rows = ["index," + ",".join(arms)]
    for index, values in enumerate(zip(*columns, strict=True), start):
        rows.append(f"{index}," + ",".join(values))
    archive = ("\n".join(rows) + "\n").encode()
    (output / "milestones.csv.gz").write_bytes(gzip.compress(archive, mtime=0))
    write_rows(output / "wins.jsonl.gz", winners)
    report = {
        "seed": seed,
        "start": start,
        "games": games,
        "arms": arms,
        "paired": {
            a + " -> " + b: compare(results[a], results[b], metrics)
            for a, b in itertools.combinations(arms, 2)
        },
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def confirm_wins(path):
    """Fresh single-game inference from Neow without consulting the stored decisions."""
    torch.set_num_threads(1)
    seen = set()
    for row in read(path):
        config = validate(row, row["seed"], row["index"])
        key = config, row["game_seed"]
        if key in seen or not row["heart_killed"]:
            raise ValueError("Unexpected winner record")
        seen.add(key)
        replay([row], Counter())
        (actual,) = play(
            [(row["index"], int(row["game_seed"]))], row["variant"], row["trials"], swap=row["swap"]
        )
        if any(row[k] != v for k, v in actual.items()):
            raise ValueError(f"Fresh inference mismatch for {key}")
        print(row["variant"], row["game_seed"], "hp", row["hp"], flush=True)
    print("verified wins", len(seen))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm", nargs="+", type=Path, action="append", help="Folder or ordered shards per arm"
    )
    p.add_argument("--seed", type=seed_value, default=918460)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--games", type=positive)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--probe-heart", action="store_true", help="Play every combined Heart entrance with heart"
    )
    p.add_argument(
        "--wins", type=Path, help="Re-infer a saved winners file instead of comparing panels"
    )
    args = p.parse_args()
    if args.wins:
        confirm_wins(args.wins)
        return
    if not args.arm or not args.games or args.start < 0 or not args.output:
        p.error("Pass --arm, --games and --output, or --wins")
    torch.set_num_threads(1)
    arms, results, lines, pairs = {}, {}, [], []
    for paths in args.arm:
        entrants = [] if args.probe_heart else None
        arm, values = verify(paths, args.seed, args.start, args.games, lines, entrants)
        name = arm["variant"] + ("-swap" if arm["swap"] else "")
        if name in arms:
            raise ValueError("Repeated arm")
        arms[name], results[name] = arm, values
        print(name, arm["counts"], flush=True)
        if args.probe_heart and arm["variant"] == "combined":
            other = "heart" + ("-swap" if arm["swap"] else "")
            if other in arms:
                raise ValueError("Repeated Heart arm")
            alt, after, rows = probe_heart(arm, values, entrants, args.seed, args.start)
            arms[other], results[other] = alt, after
            pairs.extend(zip(entrants, rows, strict=True))
            lines.extend(row for row in rows if row["heart_killed"])
            print(other, alt["counts"], flush=True)
    if args.probe_heart and not {"combined", "combined-swap"}.intersection(arms):
        p.error("--probe-heart requires a combined arm")
    save_report(args.output, args.seed, args.start, args.games, arms, results, lines)
    if args.probe_heart:
        write_rows(args.output / "hearts.jsonl.gz", pairs)


if __name__ == "__main__":
    main()
