"""Score the first full A20H run of each slot, including losses from the engine caps."""

import csv
from collections import Counter

import numpy as np
import torch
from sts_env import eval_seeds

from .characters import DEFAULT
from .environment import CONFIG, Runs
from .search import two_card_wins
from .student import Encoder, Student


def choose(logits, choices, assist, openers=None):
    picks = logits.argmax(1)
    if not assist:
        return picks, torch.zeros_like(picks, dtype=torch.bool)
    # The engine verifies immediate combat wins with no persistent resource cost.
    free = choices.free_kills
    if openers is not None:
        free = torch.where(free.any(1, keepdim=True), free, openers)
    best = logits.masked_fill(~free, -torch.inf).argmax(1)
    adjusted = torch.where(free.any(1), best, picks)
    return adjusted, adjusted != picks


@torch.no_grad()
def play(model, seed, episodes, start, assist):
    seeds = eval_seeds(seed, episodes, start=start)
    games = Runs(episodes, seed, seeds, model.character)
    encode = Encoder(games.schema, model.character)
    remaining = np.ones(episodes, dtype=bool)
    corrections = np.zeros(episodes, dtype=int)
    records = []
    for _ in range(CONFIG["decision_cap"]):
        choices = encode(games.observe())
        logits, _ = model(choices)
        openers = two_card_wins(games, choices, remaining) if assist else None
        picks, changes = choose(logits, choices, assist, openers)
        corrections += changes.numpy()
        result = games.step(choices.engine_actions(picks))
        for i in np.flatnonzero(result["terminated"] & remaining):
            records.append(
                dict(
                    character=model.character,
                    seed=seed,
                    index=start + int(i),
                    game_seed=int(seeds[i]),
                    assists=int(corrections[i]),
                    **games.result(i),
                )
            )
            remaining[i] = False
        if not remaining.any():
            return sorted(records, key=lambda r: r["index"])
    raise RuntimeError("Some evaluation games did not finish")


def summarize(records):
    total = len(records)
    hearts = sum(r["heart_killed"] for r in records)
    floors = [r["floor"] for r in records]
    acts = [sum(r["act"] >= act for r in records) for act in (2, 3, 4)]
    outcomes = Counter(r["outcome"] for r in records)
    return (
        f"Heart {hearts}/{total} ({hearts / total:.1%}) | "
        f"floor mean {np.mean(floors):.2f}, max {max(floors)} | "
        f"reached Acts 2/3/4: {acts[0]}/{acts[1]}/{acts[2]} | "
        f"outcomes {dict(sorted(outcomes.items()))}"
    )


def evaluate(paths, output, seed, episodes, start, assist, character=DEFAULT):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = None
        for path in paths:
            model = Student.load(path, character)
            records = []
            for offset in range(0, episodes, 100):
                records.extend(
                    play(model, seed, min(100, episodes - offset), start + offset, assist)
                )
            print(f"{path.name} | {summarize(records)}", flush=True)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=["model", "assist", *records[0]])
                writer.writeheader()
            writer.writerows(dict(model=str(path), assist=assist, **r) for r in records)
