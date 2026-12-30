"""Train A20 Defect drafts and Beyond elite combat from matched City boss rewards."""

import argparse
import gzip
import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, replay_games, train_seed
from sts_env.replay import OK

from scripts.defect_act1 import MODEL, finish
from scripts.defect_city import batches, branch, match_offers, parents, read, weights, write
from scripts.defect_continuation import resume
from scripts.train_defect_summit import fit
from stsbot.a20.combat_value import TurnFeatures
from stsbot.a20.defect_city import recommend
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.heart import terminal_result
from stsbot.a20.student import Student
from stsbot.cli import positive, seed_value

SOURCE = Path("experiments/defect-endgame")


def progress(state, schema, win):
    """Credit checkpoints and surviving HP, including the HP carried out of fight two."""

    def col(key):
        return state[:, schema.col("scalars", key)]

    turn = col("decision_kind") == schema.code("decision_kind", "COMBAT_TURN")
    hp = col("hp")
    floor = col("floor")

    def entry(mask):
        rows = np.flatnonzero(mask)
        return int(hp[rows[0]]) if len(rows) else 0

    first = entry(turn & (floor == 50))
    second = entry(turn & (floor == 51))
    fourth = entry(col("act") == 4)
    shield = entry(turn & (floor == 55))
    heart = entry(turn & (floor == 56))
    if win and not heart:
        raise ValueError("No Heart fight before victory")
    # Sparse Heart wins alone would give most sibling offers identical labels.
    value = (
        (first > 0)
        + 0.5 * min(first, 80) / 80
        + (second > 0)
        + 0.5 * min(second, 80) / 80
        + 2 * (fourth > 0)
        + min(fourth, 80) / 80
        + min(shield, 80) / 80
        + 3 * (heart > 0)
        + min(heart, 80) / 80
        + 6 * win
    )
    return {
        "first": first,
        "second": second,
        "fourth": fourth,
        "shield": shield,
        "heart": heart,
        "value": value,
    }


def elite_turns(st, features, schema):
    """One public input per turn. The first decision after combat supplies the label."""
    s = features.s
    combat = st[:, s["decision_kind"]] == schema.code("decision_kind", "COMBAT_TURN")
    elite = st[:, s["room_kind"]] == schema.code("room_symbol", "ELITE")
    fight = combat & elite & (st[:, s["act"]] == 3)
    for floor in np.unique(st[fight, s["floor"]]):
        steps = np.flatnonzero(fight & (st[:, s["floor"]] == floor))
        starts = steps[np.r_[True, np.diff(st[steps, s["turn"]]) != 0]]
        after = steps[-1] + 1
        survived = after < len(st)
        hp = int(st[after, s["hp"]]) if survived else 0
        yield starts, survived, hp


def collect(groups, *, train_elites=True):
    """Derive all training labels from the action traces, ignoring saved score fields."""
    schema = Runs(1, 0, character="defect").schema
    features = TurnFeatures(schema)
    samples, labels = [], []
    encounters = 0
    for start in range(0, len(groups), 10):
        batch = [(g, b) for g in groups[start : start + 10] for b in g["branches"]]
        offsets = np.cumsum([0] + [1 + len(b["actions"]) for _, b in batch])
        tables = (*features.tables, "mask", "relics") if train_elites else ("scalars", "mask")
        obs = schema.alloc_rows(int(offsets[-1]), tables)
        actions = [a for _, b in batch for a in [b["action"], *b["actions"]]]
        info = replay_games(
            config_for("defect"),
            [g["game_seed"] for g, _ in batch],
            actions,
            offsets,
            None,
            obs,
            num_threads=4,
            prefix=[a for g, _ in batch for a in g["actions"]],
            prefix_offsets=np.cumsum([0] + [len(g["actions"]) for g, _ in batch]),
        )
        if (
            (info["status"] != OK).any()
            or not info["terminated"].all()
            or info["truncated"].any()
            or not np.array_equal(info["t"], np.diff(offsets))
            or not obs["mask"][np.arange(len(actions)), actions].all()
        ):
            raise ValueError("Invalid A20H continuation")
        fresh = []
        for i, (g, b) in enumerate(batch):
            st = obs["scalars"][offsets[i] : offsets[i + 1]]
            outcome = schema.enums["outcome"][info["outcome"][i]]
            win = outcome == "VICTORY" and st[-1, features.s["act"]] == 4
            if outcome != b["outcome"] or win != b["clear"]:
                raise ValueError("Inconsistent outcome")
            b.update(progress(st, schema, bool(win)))
            if b["fourth"]:
                b["act4_step"] = int(np.flatnonzero(st[:, features.s["act"]] == 4)[0])
            if b["heart"]:
                turn = st[:, features.s["decision_kind"]] == schema.code(
                    "decision_kind", "COMBAT_TURN"
                )
                b["heart_step"] = int(np.flatnonzero(turn & (st[:, features.s["floor"]] == 56))[0])
            if not train_elites:
                continue
            for turns, won, hp in elite_turns(st, features, schema):
                fresh.extend(offsets[i] + turns)
                labels.extend([(g["game_seed"], won, hp)] * len(turns))
                encounters += 1
        if fresh:
            samples.append(features(obs, np.asarray(fresh)).astype(np.float16))
    if not train_elites:
        return
    if not samples:
        raise ValueError("No Beyond elite fights")
    print(len(groups), "offers,", encounters, "elite fights,", len(labels), "turns", flush=True)
    return np.concatenate(samples), np.asarray(labels, dtype=np.int64)


def entries(groups, checkpoint="fourth"):
    """Return all eligible prefixes in offer order, after independent replay."""
    for g in groups:
        for b in g["branches"]:
            if b[checkpoint]:
                # The forced reward is the first replayed step, omitted from b["actions"].
                step = b["heart_step"] if checkpoint == "heart" else b["act4_step"]
                actions = g["actions"] + [b["action"]] + b["actions"][: step - 1]
                yield g, b, actions


def play_spire(groups, checkpoint="fourth"):
    """Apply the two Act 4 searches in sequence, isolating one fight at a time."""
    trials = list(entries(groups, checkpoint))
    for i in range(0, len(trials), 24):
        batch = trials[i : i + 24]
        prefixes = [{"game_seed": g["game_seed"], "actions": a} for g, _, a in batch]
        tails = resume(
            prefixes,
            20,
            4,
            "defect-act1",
            spire_only=checkpoint == "fourth",
            endgame=checkpoint == "heart",
        )
        for (g, b, a), t in zip(batch, tails, strict=True):
            yield dict(t, index=g["index"], step=len(a), action=b["action"])


def apply_spire(groups, trials, checkpoint="fourth"):
    """Attach only matched Act 4 suffixes, and recompute the labels from their actions."""
    changed = []
    game = Runs(1, 0, character="defect")
    for (g, b, prefix), t in zip(entries(groups, checkpoint), trials, strict=True):
        if (g["game_seed"], g["index"], b["action"], len(prefix)) != (
            t["game_seed"],
            t["index"],
            t["action"],
            t["step"],
        ) or t["heart_killed"] != t["clear"]:
            raise ValueError("Invalid Act 4 comparison")
        # Check the engine's Heart flag, keys and final HP even on training seeds.
        actions = prefix + t["actions"]
        (episode,), _ = replay_episodes(
            config_for("defect"),
            [g["game_seed"]],
            actions,
            [0, len(actions)],
            [len(actions) - 1],
            num_threads=1,
        )
        if episode is None or not episode.observation()["mask"][0, actions[-1]]:
            raise ValueError("Invalid Act 4 suffix")
        state = episode.observation()["scalars"][0]
        game.env.load_episode(0, episode)
        result = game.step([actions[-1]])
        if not result["terminated"][0]:
            raise ValueError("Unfinished Act 4 suffix")
        actual = terminal_result(game, 0, state, result)
        if any(t[k] != v for k, v in actual.items()):
            raise ValueError("Inconsistent Act 4 result")
        b.update(
            actions=actions[len(g["actions"]) + 1 :],
            outcome=t["outcome"],
            clear=t["clear"],
            floor=t["floor"],
        )
        changed.append(dict(g, branches=[b]))
    collect(changed, train_elites=False)


def credit(groups):
    """Count improvements and regressions against skipping the same offer."""
    counts = {}
    for g in groups:
        skip = next(b for b in g["branches"] if b["card"] == "SKIP")
        for b in g["branches"]:
            if b is skip:
                continue
            pair = counts.setdefault(b["card"], Counter())
            pair["offers"] += 1
            for key in ("first", "second", "fourth", "heart", "clear"):
                pair[f"{key}/gain"] += int(b[key] > 0 and not skip[key])
                pair[f"{key}/loss"] += int(skip[key] > 0 and not b[key])
    return counts


def check_draft(groups):
    """Compare the existing choice and the learned pick out of fold by Neow start."""
    totals = Counter()
    for fold in range(5):
        model = weights([g for g in groups if g["index"] % 5 != fold], label="value")
        for g in groups:
            if g["index"] % 5 != fold:
                continue
            prior = g["prior"]
            action = recommend(g["design"], prior, model)
            totals["changed"] += action != prior
            outcomes = {b["action"]: b for b in g["branches"]}
            for label, a in (("prior", prior), ("learned", action)):
                for key in ("first", "second", "fourth", "heart", "clear"):
                    totals[f"{label}/{key}"] += int(outcomes[a][key] > 0)
                totals[f"{label}/value"] += outcomes[a]["value"]
    return dict(totals)


def example(path, *, relics=False):
    """Start training examples at Neow. Compare recorded actions only afterwards."""
    saved = read(path)
    seed = saved[0]["seed"]
    seeds = [int(train_seed(seed, 0, r["index"])) for r in saved]
    for r, game_seed in zip(saved, seeds, strict=True):
        if r["seed_type"] != "train" or r["seed"] != seed or game_seed != r["game_seed"]:
            raise ValueError("Not a training example")
    torch.set_num_threads(1)
    game = Runs(len(saved), seed, seeds, "defect")
    policy = SmallPolicy(game, Student.load(MODEL, "defect"), "defect-act1")
    policy.defect.use_endgame_policy()
    policy.defect.builder.heart_relics = relics
    results = finish(game, policy, [{"actions": []} for _ in saved], target=4)
    for result, r in zip(results, saved, strict=True):
        stats = {k: v for k, v in result.items() if k != "actions"}
        print(json.dumps({"index": r["index"], **stats}))
        print("Matches saved actions:", result["actions"] == r["actions"])
    if any(not result["heart_killed"] for result in results):
        raise ValueError("Training example did not defeat the Heart")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("collect", "branch", "spire", "fit", "example"))
    p.add_argument("--directory", type=Path, default=SOURCE)
    p.add_argument("--heart-relics", action="store_true", help="run the A20 relic examples")
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=positive, default=8)
    p.add_argument("--seed", type=seed_value, default=8201147)
    p.add_argument("--episodes", type=positive, default=4608)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.heart_relics and args.mode != "example":
        p.error("--heart-relics requires example")
    if args.mode == "example":
        name = "relic-wins.jsonl.gz" if args.heart_relics else "training-win.jsonl.gz"
        example(args.directory / name, relics=args.heart_relics)
        return
    inputs = args.directory / "parents.jsonl.gz"
    trials = args.directory / "trials.jsonl.gz"
    if args.mode == "collect":
        tasks = [
            (args.seed, range(i, min(i + 128, args.episodes))) for i in range(0, args.episodes, 128)
        ]
        write(inputs, partial(parents, level=20), tasks, args.workers)
        return
    rows = read(inputs)
    if args.mode == "branch":
        write(trials, partial(branch, level=20), batches(rows, level=20), args.workers)
        return
    torch.set_num_threads(1)
    spire = args.directory / "spire.jsonl.gz"
    heart = args.directory / "heart.jsonl.gz"
    groups = match_offers(rows, read(trials), 20)
    if args.mode == "spire":
        collect(groups, train_elites=False)
        for path, checkpoint in ((spire, "fourth"), (heart, "heart")):
            records = list(play_spire(groups, checkpoint))
            apply_spire(groups, records, checkpoint)
            with gzip.open(path, "wt", encoding="utf8") as f:
                for record in records:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
        return
    if not args.output:
        p.error("fit requires --output")
    x, outcomes = collect(groups)
    report = report_draft(groups, read(spire), read(heart), args.output)
    (args.directory / "credit.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    fit(x, outcomes, args.device, args.output / "planner/elite.npz", reference=False)


def stage_results(groups):
    return {
        "reached_heart": sum(b["heart"] > 0 for g in groups for b in g["branches"]),
        "wins": sum(b["clear"] for g in groups for b in g["branches"]),
        "out_of_fold": check_draft(groups),
    }


def report_draft(groups, trials, hearts, output):
    before = stage_results(groups)
    apply_spire(groups, trials)
    spire = stage_results(groups)
    apply_spire(groups, hearts, "heart")
    report = {
        "pre_spire": before,
        "spire_only": spire,
        "offers": len(groups),
        "branches": sum(len(g["branches"]) for g in groups),
        "reached": {
            key: sum(b[key] > 0 for g in groups for b in g["branches"])
            for key in ("first", "second", "fourth", "heart", "clear")
        },
        "out_of_fold": check_draft(groups),
        "versus_skip": credit(groups),
    }
    print("All branches", report["reached"], flush=True)
    print("Out of fold", report["out_of_fold"], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "endgame.json").write_text(
        json.dumps(weights(groups, label="value"), sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    return report


if __name__ == "__main__":
    main()
