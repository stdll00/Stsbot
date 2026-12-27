"""Compare all legal Act 1 boss relics on identical training prefixes."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env import replay_games, train_seed

from scripts.defect_continuation import resume
from scripts.defect_credit import verify
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.tactics import RELICS, SOURCE, VERB
from stsbot.cli import positive


def forks(batch):
    schema = Runs(1, 0, character="defect").schema
    kind = schema.code("decision_kind", "BOSS_RELIC")
    offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
    obs = schema.alloc_rows(int(offsets[-1]), ("scalars", "options", "mask"))
    replay_games(
        config_for("defect", ascension=20),
        [r["game_seed"] for r in batch],
        [a for r in batch for a in r["actions"]],
        offsets,
        None,
        obs,
        num_threads=1,
    )
    children = []
    for i, r in enumerate(batch):
        state = obs["scalars"][offsets[i] : offsets[i + 1]]
        positions = np.flatnonzero(state[:, schema.col("scalars", "decision_kind")] == kind)
        if not len(positions):
            raise ValueError("Expected one boss relic offer")
        # Preserve potion use before the final relic pick.
        j = int(positions[-1])
        k = offsets[i] + j
        for a in np.flatnonzero(obs["mask"][k]):
            if VERB[a] == "CHOOSE_OPTION":
                relic = RELICS[obs["options"][k, SOURCE[a], 1]]
                children.append(
                    dict(
                        r,
                        relic=relic,
                        action=int(a),
                        prior=r["actions"][j],
                        actions=r["actions"][:j] + [int(a)],
                    )
                )
    return children


def run(batch):
    children = forks(batch)
    results = resume(children, 20, 2, "defect-act1", start_act=1, merged=True)
    return [
        dict(
            r,
            actions=r["actions"] + out["actions"],
            floor=out["floor"],
            outcome=out["outcome"],
            clear=out["clear"],
        )
        for r, out in zip(children, results, strict=True)
    ]


def fit(rows):
    """Shrink the clear-rate difference against the other two relics toward zero."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["game_seed"]].append(row)
    count, delta = Counter(), Counter()
    for group in groups.values():
        if len(group) != 3 or len({r["relic"] for r in group}) != 3:
            raise ValueError("Expected three distinct boss relics")
        wins = sum(r["clear"] for r in group)
        for r in group:
            name = r["relic"]
            count[name] += 1
            delta[name] += (3 * int(r["clear"]) - wins) / 2
    return {name: round(delta[name] / (count[name] + 40), 6) for name in sorted(count)}


def validate(batch, rows):
    for branch, row in zip(forks(batch), rows, strict=True):
        prefix = branch.pop("actions")
        if any(row[k] != v for k, v in branch.items()) or row["actions"][: len(prefix)] != prefix:
            raise ValueError("Mismatched relic or prefix")
    verify(rows, 20, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("experiments/defect-act1/credit.jsonl.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=positive, default=1024)
    p.add_argument("--workers", type=positive, default=8)
    p.add_argument("--fit", type=Path, help="fit and save scores from existing output")
    args = p.parse_args()
    groups = []
    with gzip.open(args.input, "rt") as f:
        for r in map(json.loads, f):
            if r["game_seed"] != train_seed(r["seed"], 0, r["index"]) or r["ascension"] != 20:
                raise ValueError("Expected A20 training rows")
            # Keep one approach per seed, including the student's original pick only.
            for b in r["branches"]:
                if b["action"] == r["prior"] and b["clear"]:
                    groups.append(
                        {k: r[k] for k in ("seed", "index", "game_seed", "ascension")}
                        | {"actions": r["actions"] + b["actions"]}
                    )
            if len(groups) >= args.episodes:
                break
    if len(groups) != args.episodes:
        raise ValueError("Not enough surviving training seeds")
    batch_size = 24
    batches = [groups[i : i + batch_size] for i in range(0, len(groups), batch_size)]
    if args.fit:
        with gzip.open(args.output, "rt") as f:
            rows = list(map(json.loads, f))
        if not groups or len(rows) != 3 * len(groups):
            raise ValueError("Incomplete training cohort")
        start = 0
        for batch in batches:
            end = start + 3 * len(batch)
            validate(batch, rows[start:end])
            start = end
        args.fit.parent.mkdir(parents=True, exist_ok=True)
        args.fit.write_text(json.dumps(fit(rows), indent=2) + "\n", encoding="utf8")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, gzip.open(args.output, "wt") as f:
        for i, batch in enumerate(pool.map(run, batches)):
            for row in batch:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            print(i + 1, len(batch), flush=True)


if __name__ == "__main__":
    main()
