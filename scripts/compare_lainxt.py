"""Validate matched seeds, then save per-run results and summary counts."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, train_seed

from scripts.lainxt_runs import EXPERIMENT, ROOT, TEST, TRAIN, VALID
from scripts.model_versions import MODELS
from stsbot.a20.environment import Runs
from stsbot.a20.ooc import CARDS, KINDS, RELICS, Screens, inputs
from stsbot.a20.student import Student


@torch.inference_mode()
def low_hp_choices(ch, path):
    # Use only the last (held-out) snapshot batch. Both rest and smith must be legal.
    model = Student.load(path, ch)
    screens = Screens(Runs(1, 0, character=ch).schema)
    with np.load(ROOT / ch / "batch-896.npz") as z:
        obs = dict(z)
    rest = CARDS + RELICS
    samples = []
    for i in np.flatnonzero(obs["scalars"][:, 0] == screens.kinds[1]):
        sample = screens.sample(obs, i)
        if sample and sample[4][2] < 0.5 and {rest, rest + 1} <= set(sample[2]):
            samples.append(sample)
    if not samples:
        return {"total": 0, "confident": 0, "smith": 0}
    batch = inputs(samples)
    prob, idx = model.ooc(*batch).softmax(1).topk(2, dim=1)
    use = prob[:, 0] - prob[:, 1] >= model.ooc.margin[1]
    picked = batch[1].gather(1, idx[:, :1]).flatten()
    return {
        "total": len(samples),
        "confident": int(use.sum()),
        "smith": int(((picked == rest + 1) & use).sum()),
    }


def compare(ch, mode, seed, n):
    paths = {"base": MODELS[ch], "lainxt": Path("models/a20") / ch / "lainxt.npz"}
    if mode == "valid":
        for kind in KINDS:
            name = f"only-{kind.lower()}"
            paths[name] = ROOT / ch / f"{name}.npz"
    runs = {}
    summary = {}
    expected = [int(eval_seed(seed, i)) for i in range(n)]
    if set(expected).intersection(int(train_seed(TRAIN, 0, i)) for i in range(1024)):
        raise ValueError("Train and evaluation seeds overlap")
    for name, path in paths.items():
        rows = json.loads((ROOT / ch / f"{mode}-{path.stem}.json").read_text())
        if (
            len(rows) != n
            or len(set(expected)) != n
            or any(
                row["index"] != i
                or row["game_seed"] != expected[i]
                or row["illegal_actions"]
                or row["ascension"] != 20
                or row["start_floor"] != 0
                for i, row in enumerate(rows)
            )
        ):
            raise ValueError(f"Invalid or incomplete {mode} run for {path}")
        runs[name] = rows
        summary[name] = {
            "path": path.as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mean_floor": float(np.mean([r["floor"] for r in rows])),
            **{f"act{k}": sum(r["act"] >= k for r in rows) for k in (2, 3, 4)},
            "floor50": sum(r["floor"] >= 50 for r in rows),
            "heart": sum(r["heart_killed"] for r in rows),
        }
    pairs = []
    for i in range(n):
        pair = {"character": ch, "seed": seed, "index": i, "game_seed": expected[i]}
        for name, rows in runs.items():
            for field in ("act", "floor", "heart_killed"):
                pair[f"{name}_{field}"] = rows[i][field]
        pairs.append(pair)
    diff = np.array([r["lainxt_floor"] - r["base_floor"] for r in pairs])
    summary["pairs"] = {
        "n": n,
        "seed": seed,
        "higher": int(sum(diff > 0)),
        "lower": int(sum(diff < 0)),
        "mean_floor_delta": float(diff.mean()),
        "paired_se": float(diff.std(ddof=1) / np.sqrt(n)),
    }
    if mode == "valid":
        summary["low_hp_choices"] = low_hp_choices(ch, paths["lainxt"])
    return pairs, summary


def main():
    torch.set_num_threads(1)
    out = {}
    for mode, seed, n in (("valid", VALID, 256), ("test", TEST, 1024)):
        out[mode] = {}
        rows = []
        for ch in ("silent", "defect", "watcher"):
            pairs, summary = compare(ch, mode, seed, n)
            rows.extend(pairs)
            out[mode][ch] = summary
        with (EXPERIMENT / f"{mode}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    text = json.dumps(out, indent=2)
    (EXPERIMENT / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
