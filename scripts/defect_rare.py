"""Compare each Act 1 boss card with skipping, through the City boss."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env import replay_games, train_seed

from scripts.defect_continuation import resume
from scripts.defect_credit import fit, verify
from stsbot.a20.defect_act1 import offers
from stsbot.a20.environment import Runs, config_for
from stsbot.cli import positive


def reward_positions(batch, level, floor):
    """Yield the first optional card offer on the requested boss floor."""
    schema = Runs(1, 0, character="defect", ascension=level).schema
    offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
    obs = schema.alloc_rows(int(offsets[-1]), ("scalars", "cards", "mask"))
    replay_games(
        config_for("defect", ascension=level),
        [r["game_seed"] for r in batch],
        [a for r in batch for a in r["actions"]],
        offsets,
        None,
        obs,
        num_threads=1,
    )
    state = obs["scalars"]
    reward = (state[:, schema.col("scalars", "floor")] == floor) & (
        state[:, schema.col("scalars", "decision_kind")]
        == schema.code("decision_kind", "CARD_REWARD")
    )
    for i, r in enumerate(batch):
        for k in np.flatnonzero(reward[offsets[i] : offsets[i + 1]]):
            choices = offers(obs, offsets[i] + k)
            if "SKIP" not in choices.values() or len(choices) < 2:
                continue
            yield r, int(k), choices, obs, offsets[i] + k, schema
            break


def forks(batch):
    return [
        dict(
            r,
            actions=r["actions"][:k],
            branches=[{"action": a, "card": name} for a, name in choices.items()],
        )
        for r, k, choices, *_ in reward_positions(batch, 20, 16)
    ]


def run(batch):
    groups = forks(batch)
    continue_offers(groups, level=20, act=1, merged=True)
    return groups


def continue_offers(groups, *, level, act, merged=False, target=None):
    """Apply each candidate to the same prefix, then play through the chosen act."""
    children = [
        {"game_seed": g["game_seed"], "actions": g["actions"] + [b["action"]]}
        for g in groups
        for b in g["branches"]
    ]
    if children:
        rows = resume(
            children,
            level,
            target or act + 1,
            "defect-act1",
            start_act=act,
            merged=merged,
            beyond=act == 2 and target is None,
            pre_heart=target == 4,
        )
        for b, row in zip((b for g in groups for b in g["branches"]), rows, strict=True):
            b.update(
                actions=row["actions"],
                clear=row["clear"],
                floor=row["floor"],
                outcome=row["outcome"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=positive, default=8)
    p.add_argument("--fit", type=Path)
    args = p.parse_args()
    starts = {}
    with gzip.open("experiments/defect-act1/relics/relics2.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if (
                row["game_seed"] != train_seed(row["seed"], 0, row["index"])
                or row["ascension"] != 20
            ):
                raise ValueError("Not an A20 training seed")
            starts.setdefault(
                row["game_seed"],
                {k: row[k] for k in ("seed", "index", "ascension", "game_seed", "actions")},
            )
    rows = list(starts.values())
    batches = [rows[i : i + 20] for i in range(0, len(rows), 20)]
    if args.fit:
        args.fit.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.output, "rt") as f:
            records = list(map(json.loads, f))
        expected = (g for batch in batches for g in forks(batch))
        for actual, g in zip(records, expected, strict=True):
            branches = g.pop("branches")
            if any(actual[k] != v for k, v in g.items()) or [
                (b["action"], b["card"]) for b in branches
            ] != [(b["action"], b["card"]) for b in actual["branches"]]:
                raise ValueError("Mismatched prefix or offers")
        verify(
            [
                dict(
                    b, game_seed=g["game_seed"], actions=g["actions"] + [b["action"]] + b["actions"]
                )
                for g in records
                for b in g["branches"]
            ],
            20,
            2,
        )
        args.fit.write_text(
            json.dumps(fit(records), indent=2, sort_keys=True) + "\n", encoding="utf8"
        )
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, gzip.open(args.output, "wt") as f:
        for i, batch in enumerate(pool.map(run, batches)):
            for group in batch:
                f.write(json.dumps(group, separators=(",", ":")) + "\n")
            print(i, len(batch), flush=True)


if __name__ == "__main__":
    main()
