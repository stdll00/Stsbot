"""Measure the effect of an A20 boss relic against every sibling and skipping."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from sts_env import replay_episodes, replay_games
from sts_env.replay import OK, UNFINISHED

from scripts.defect_city import batches, read
from scripts.defect_continuation import resume
from scripts.defect_credit import verify
from scripts.defect_endgame import SOURCE, collect
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.heart import terminal_result
from stsbot.a20.tactics import RELICS, VERB
from stsbot.a20.tactics import SOURCE as SLOT
from stsbot.cli import positive


def offers(batch, act):
    schema = Runs(1, 0, character="defect").schema
    offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
    obs = schema.alloc_rows(int(offsets[-1]), ("scalars", "options", "mask"))
    actions = [a for r in batch for a in r["actions"]]
    info = replay_games(
        config_for("defect", ascension=20),
        [r["game_seed"] for r in batch],
        actions,
        offsets,
        None,
        obs,
        num_threads=1,
    )
    if (
        not np.array_equal(info["t"], np.diff(offsets))
        or info["truncated"].any()
        or not np.isin(info["status"], [OK, UNFINISHED]).all()
        or not obs["mask"][np.arange(len(actions)), actions].all()
    ):
        raise ValueError("Invalid boss relic parent")
    state = obs["scalars"]
    relic = (state[:, schema.col("scalars", "act")] == act) & (
        state[:, schema.col("scalars", "decision_kind")]
        == schema.code("decision_kind", "BOSS_RELIC")
    )
    groups = []
    for i, row in enumerate(batch):
        positions = np.flatnonzero(relic[offsets[i] : offsets[i + 1]])
        if not len(positions):
            raise ValueError("No boss relic selection")
        step = int(positions[-1])
        j = offsets[i] + step
        choices = {}
        for action in np.flatnonzero(obs["mask"][j]):
            if VERB[action] == "CHOOSE_OPTION":
                choices[int(action)] = RELICS[obs["options"][j, SLOT[action], 1]]
            elif VERB[action] == "SKIP":
                choices[int(action)] = "SKIP"
        prior = row["actions"][step]
        if (
            prior not in choices
            or "SKIP" not in choices.values()
            or len(set(choices.values())) != 4
        ):
            raise ValueError("Incomplete boss relic offer")
        groups.append(
            {
                "game_seed": row["game_seed"],
                "step": step,
                "prior": prior,
                "branches": [{"action": a, "relic": k} for a, k in choices.items()],
            }
        )
    return groups


def branch(batch, act):
    groups = offers(batch, act)
    children = [
        {"game_seed": g["game_seed"], "actions": r["actions"][: g["step"]] + [b["action"]]}
        for g, r in zip(groups, batch, strict=True)
        for b in g["branches"]
    ]
    result = resume(children, 20, 4, "defect-act1", start_act=act, endgame=True)
    for b, r in zip((b for g in groups for b in g["branches"]), result, strict=True):
        b.update({k: r[k] for k in ("actions", "floor", "hp", "outcome", "heart_killed")})
    return groups


def tasks(rows, act):
    batches(rows, level=20)
    eligible = [r for r in rows if (r["clear"] if act == 2 else r["floor"] >= 17)]
    return [eligible[i : i + 32] for i in range(0, len(eligible), 32)]


def check_results(batch):
    """Reconstruct final ep_stats, including HP and the engine's Heart kill flag."""
    games = Runs(len(batch), 0, character="defect")
    moves = [g["actions"] + [b["action"]] + b["actions"] for g, b in batch]
    episodes, _ = replay_episodes(
        config_for("defect"),
        [g["game_seed"] for g, _ in batch],
        [a for row in moves for a in row],
        np.cumsum([0, *map(len, moves)]),
        [len(row) - 1 for row in moves],
        num_threads=3,
    )
    states = []
    for i, episode in enumerate(episodes):
        if episode is None:
            raise ValueError("Invalid boss relic continuation")
        games.env.load_episode(i, episode)
        states.append(episode.observation()["scalars"][0].copy())
    last = games.step([row[-1] for row in moves])
    if not last["terminated"].all():
        raise ValueError("Unfinished boss relic continuation")
    for i, (_, b) in enumerate(batch):
        actual = terminal_result(games, i, states[i], last)
        if any(actual[k] != b[k] for k in ("floor", "outcome", "hp", "heart_killed")):
            raise ValueError("Incorrect boss relic result")


def validate(rows, trials, act):
    jobs = tasks(rows, act)
    verify(rows, 20, 2)
    groups = []
    i = 0
    for batch in jobs:
        for r, expected in zip(batch, offers(batch, act), strict=True):
            if i == len(trials):
                raise ValueError("Missing boss relic offer")
            trial = trials[i]
            i += 1
            names = [(b["action"], b["relic"]) for b in trial["branches"]]
            if any(expected[k] != trial[k] for k in ("game_seed", "step", "prior")) or names != [
                (b["action"], b["relic"]) for b in expected["branches"]
            ]:
                raise ValueError("Incorrect boss relic offer or prefix")
            branches = [dict(b, clear=bool(b["heart_killed"])) for b in trial["branches"]]
            groups.append(
                dict(
                    trial,
                    index=r["index"],
                    actions=r["actions"][: trial["step"]],
                    branches=branches,
                )
            )
    if not groups or i != len(trials):
        raise ValueError("Unexpected boss relic offer count")
    collect(groups, train_elites=False)
    endings = [(g, b) for g in groups for b in g["branches"]]
    for j in range(0, len(endings), 96):
        check_results(endings[j : j + 96])
    return groups


def utility(b):
    """Reward getting through the City and carrying HP through the final four fights."""
    return (
        0.4 * (b["floor"] >= 33) + 1.2 * (b["floor"] >= 34) + 0.3 * (b["floor"] >= 45) + b["value"]
    )


def fit(groups):
    """Compare each relic to the other two and skipping within the same run."""
    totals = defaultdict(float)
    counts = Counter()
    for g in groups:
        branches = g["branches"]
        value = sum(utility(b) for b in branches)
        for b in branches:
            name = b["relic"]
            counts[name] += 1
            totals[name] += (len(branches) * utility(b) - value) / (len(branches) - 1)
    return {k: round(totals[k] / (counts[k] + 50), 6) for k in sorted(totals)}


def comparison(groups):
    """At each checkpoint count both newly successful and lost runs versus skipping."""
    table = defaultdict(Counter)
    for g in groups:
        skip = next(b for b in g["branches"] if b["relic"] == "SKIP")
        for b in g["branches"]:
            if b is skip:
                continue
            stats = table[b["relic"]]
            stats["offered"] += 1
            for key, floor in [
                ("city", 34),
                ("first", 50),
                ("second", 51),
                ("fourth", 55),
                ("heart", 56),
                ("kill", 57),
            ]:
                stats[key + "/gain"] += int(b["floor"] >= floor > skip["floor"])
                stats[key + "/loss"] += int(b["floor"] < floor <= skip["floor"])
    return table


def evaluate(groups, margin):
    """Make every prediction without fitting on the seed being scored."""
    totals = Counter()
    for fold in range(5):
        gain = fit([g for g in groups if g["index"] % 5 != fold])
        for g in groups:
            if g["index"] % 5 != fold:
                continue
            branches = g["branches"]
            prior = next(b for b in branches if b["action"] == g["prior"])
            best = max(branches, key=lambda b: gain.get(b["relic"], 0))
            if gain.get(best["relic"], 0) <= gain.get(prior["relic"], 0) + margin:
                best = prior
            totals["changed"] += best is not prior
            for name, b in (("prior", prior), ("fitted", best)):
                for target in (33, 34, 45, 50, 51, 55, 56, 57):
                    totals[f"{name}/{target}"] += b["floor"] >= target
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents", type=Path, default=SOURCE / "parents.jsonl.gz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=positive, default=5)
    p.add_argument("--act", type=int, choices=(1, 2), required=True)
    p.add_argument("--fit", type=Path, help="verify existing output and write matched comparisons")
    args = p.parse_args()
    rows = read(args.parents)
    if args.fit:
        groups = validate(rows, read(args.output), args.act)
        summary = {
            "act": args.act,
            "offers": len(groups),
            "gain": fit(groups),
            "vs_skip": comparison(groups),
            "out_of_fold": {
                str(margin): evaluate(groups, margin) for margin in (0, 0.05, 0.1, 0.2)
            },
        }
        args.fit.parent.mkdir(parents=True, exist_ok=True)
        args.fit.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf8")
        return
    jobs = tasks(rows, args.act)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, gzip.open(args.output, "wt") as f:
        for i, groups in enumerate(pool.map(partial(branch, act=args.act), jobs), 1):
            for g in groups:
                f.write(json.dumps(g, separators=(",", ":")) + "\n")
            f.flush()
            print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
