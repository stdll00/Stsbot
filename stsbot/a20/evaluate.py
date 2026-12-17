"""Score the first full A20H run of each slot, including losses from the engine caps."""

import csv
from collections import Counter

import numpy as np
import torch
from sts_env import eval_seeds

from .characters import DEFAULT
from .environment import CONFIG, Runs
from .search import two_card_wins
from .student import Student
from .tactics import Tactics
from .turn import TurnSearch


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
def play(model, seed, episodes, start, assist, strategy="auto"):
    seeds = eval_seeds(seed, episodes, start=start)
    games = Runs(episodes, seed, seeds, model.character)
    encode = model.encoder(games.schema)
    if strategy == "auto":
        strategy = "rules" if model.tactical else "basic"
    rules = Tactics(games.schema, model.character) if assist and strategy != "basic" else None
    search = TurnSearch(games) if assist and strategy == "search" else None
    remaining = np.ones(episodes, dtype=bool)
    corrections = np.zeros(episodes, dtype=int)
    stats = games.schema
    fields = {c.name: c.offset for c in stats["scalars"].columns}
    boss = stats.code("room_symbol", "BOSS")
    combat = stats.code("decision_kind", "COMBAT_TURN")
    boss_hp = np.full(episodes, -1)
    elites = np.zeros(episodes, dtype=int)
    elite_won = stats.col("events", "elite_won")
    keys = [fields[f"{color}_key"] for color in ("ruby", "sapphire", "emerald")]
    records = []
    for _ in range(CONFIG["decision_cap"]):
        obs = games.observe()
        state = obs["scalars"]
        arrived = (
            (state[:, fields["act"]] == 1)
            & (state[:, fields["room_kind"]] == boss)
            & (state[:, fields["decision_kind"]] == combat)
            & (boss_hp < 0)
        )
        boss_hp[arrived] = state[arrived, fields["hp"]]
        choices = encode(obs)
        logits, _ = model(choices)
        openers = two_card_wins(games, choices, remaining) if assist else None
        picks, _ = choose(logits, choices, assist, openers)
        actions = choices.engine_actions(picks)
        if rules:
            rules.apply(obs, actions, logits, choices, remaining)
        if search:
            certain = (choices.free_kills | openers).any(1).numpy()
            plans = search.plan(remaining & ~certain)
            planned = plans >= 0
            actions[planned] = plans[planned]
        corrections += actions != choices.engine_actions(logits.argmax(1))
        result = games.step(actions)
        elites += result["events"][:, elite_won]
        for i in np.flatnonzero(result["terminated"] & remaining):
            records.append(
                dict(
                    character=model.character,
                    seed=seed,
                    index=start + int(i),
                    game_seed=int(seeds[i]),
                    assists=int(corrections[i]),
                    strategy=strategy if assist else "none",
                    elite_wins=int(elites[i]),
                    act1_boss_hp=int(boss_hp[i]) if boss_hp[i] >= 0 else None,
                    keys=int(state[i, keys].sum()),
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


def score(model, seed, episodes, start, assist=True, strategy="auto"):
    records = []
    for offset in range(0, episodes, 100):
        records.extend(
            play(model, seed, min(100, episodes - offset), start + offset, assist, strategy)
        )
    return records


def evaluate(paths, output, seed, episodes, start, assist, character=DEFAULT, strategy="auto"):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = None
        for path in paths:
            model = Student.load(path, character)
            records = score(model, seed, episodes, start, assist, strategy)
            print(f"{path.name} | {summarize(records)}", flush=True)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=["model", "assist", *records[0]])
                writer.writeheader()
            writer.writerows(dict(model=str(path), assist=assist, **r) for r in records)
