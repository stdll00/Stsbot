"""Fit a public Silent A20 card ranking to paired outcomes from training seeds only."""

import json
from collections import defaultdict

import numpy as np
from sts_env import replay_episodes

from scripts.silent_oracle import CFG, ROOT, read, seeds
from stsbot.a20.environment import Runs
from stsbot.a20.silent_credit import RewardView, design


def value(row):
    f = row["floor"]
    return (
        f / 57
        + 0.15 * (f >= 17)
        + 0.25 * (f >= 34)
        + 0.25 * (f >= 50)
        + 0.35 * (row["act"] == 4)
        + 0.4 * (f >= 56)
        + row["heart_killed"]
    )


def samples():
    expected = seeds("train", 512)
    base = {r["index"]: r for r in read(ROOT / "train.gz")}
    if len(base) != 512 or any(int(base[i]["seed"]) != s for i, s in enumerate(expected)):
        raise ValueError("Wrong training roots")
    view = RewardView(Runs(1, 2026, [1], "silent").schema)
    groups = defaultdict(list)
    for part in range(2):
        for row in read(ROOT / f"cards{part}.gz"):
            t, kind, _, prior, move, *_ = row["changes"][0]
            root = base[row["index"]]
            if (
                row["seed"] != root["seed"]
                or kind != "CARD_REWARD"
                or prior != root["actions"][t]
                or row["actions"][:t] != root["actions"][:t]
                or row["actions"][t] != move
            ):
                raise ValueError("Misaligned fork")
            groups[row["index"], t].append((move, value(row)))
    for (i, t), outcomes in sorted(groups.items()):
        root = base[i]
        a = root["actions"]
        episode = replay_episodes(CFG, [expected[i]], a, [0, len(a)], [t], num_threads=1)[0][0]
        offer = view.describe(episode.observation(), 0)
        if not offer or a[t] not in offer["choices"]:
            continue
        designs = dict(zip(offer["choices"], design(offer), strict=True))
        for move, score in outcomes:
            if move not in designs:
                continue
            x = designs[move].copy()
            for k, v in designs[a[t]].items():
                x[k] = x.get(k, 0.0) - v
            yield i, x, score - value(root)


def fit():
    rows = list(samples())
    keys = sorted({k for _, x, _ in rows for k in x})
    matrix = np.array([[x.get(k, 0.0) for k in keys] for _, x, _ in rows])
    target = np.array([y for _, _, y in rows])
    w = np.linalg.solve(matrix.T @ matrix + 32 * np.eye(len(keys)), matrix.T @ target)
    policy = {
        "weights": dict(zip(keys, w.tolist(), strict=True)),
        "margin": 6,
        "first_floor": 1,
        "parents": len({i for i, _, _ in rows}),
        "pairs": len(rows),
    }
    print("training", policy["parents"], policy["pairs"])
    (ROOT / "student.json").write_text(json.dumps(policy, indent=2), encoding="utf8")


if __name__ == "__main__":
    fit()
