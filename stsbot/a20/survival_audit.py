"""Apply the survival guard to all archived key-guard runs and replay changed runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env._native import EnvEpisode

from ..cli import positive
from . import heart
from .environment import CONFIG, Runs
from .heart_trial import baseline
from .review import MODEL, restore, snapshot
from .survival import Survival
from .teacher import prepare


def first_change(record):
    game = Runs(1, record["seed"])
    guard = Survival(game, heart.select)
    obs = heart.trace_ironclad(record, game.schema, [])
    positions = np.flatnonzero(guard.candidates(obs["scalars"]) & (obs["mask"].sum(1) > 1))
    if not len(positions):
        return None
    episode = EnvEpisode(CONFIG, record["game_seed"])
    actions = record["actions"]
    j = 0
    for i in positions:
        for a in actions[j:i]:
            episode.step(a)
        j = int(i)
        restore(game, episode)
        current = snapshot(game)
        action, reason = guard.adjust(current, actions[j])
        if action != actions[j]:
            return j, reason
    return None


def audit(record):
    change = first_change(record)
    if not change:
        return None
    step, reason = change

    def bind(game):
        guard = Survival(game, heart.select)
        original = iter(record["actions"][:step])
        checked = False

        def play(obs, screen):
            nonlocal checked
            move = next(original, None)
            if move is not None:
                return move
            if not checked:
                if guard.keys.choose(obs, screen, heart.select) != record["actions"][step]:
                    raise ValueError(f"Policy mismatch for {record['index']} at {step}")
                checked = True
            return guard(obs, screen)

        return play

    d = heart._run(record["seed"], record["index"], "ironclad", bind)
    if d["actions"][step] == record["actions"][step]:
        raise ValueError("Intervention failed to reproduce")
    heart.replay(d)
    return dict(
        d,
        strategy="survival",
        model_sha256=record["model_sha256"],
        intervention={"step": step, "reason": reason},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("runs/a20/survival.jsonl"))
    parser.add_argument("--workers", type=positive, default=2)
    args = parser.parse_args()
    rows = baseline(args.records)
    teacher = Path("runs/a20/teacher")
    prepare(teacher, "ironclad")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(
            max_workers=args.workers, initializer=heart._init, initargs=(teacher, MODEL, "ironclad")
        ) as pool,
        args.output.open("w") as f,
    ):
        for d in pool.map(audit, rows, chunksize=4):
            if d:
                print(json.dumps(d, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    main()
