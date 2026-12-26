"""Isolate each decision type on validation games, retaining the same learned parameters."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts.lainxt_runs import ROOT, VALID, evaluate_batch
from stsbot.a20.evaluate import summarize
from stsbot.a20.ooc import KINDS
from stsbot.a20.student import Student


def main():
    p = argparse.ArgumentParser()
    p.add_argument("character", choices=("defect", "silent", "watcher"))
    ch = p.parse_args().character
    torch.set_num_threads(1)
    model = Student.load(Path("models/a20") / ch / "lainxt.npz", ch)
    threshold = model.ooc.margin.clone()
    tasks = []
    for k, kind in enumerate(KINDS):
        model.ooc.margin.fill_(2)
        model.ooc.margin[k] = threshold[k]
        path = ROOT / ch / f"only-{kind.lower()}.npz"
        model.save(path)
        tasks.append((ch, path, VALID, 0, 256))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for task, records in zip(tasks, pool.map(evaluate_batch, tasks), strict=True):
            name = task[1].stem
            (ROOT / ch / f"valid-{name}.json").write_text(json.dumps(records))
            print(ch, name, summarize(records), flush=True)


if __name__ == "__main__":
    main()
