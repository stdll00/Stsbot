"""Train small character policies from short, public-information turn searches."""

import json
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, replay_games, train_seed

from .characters import PROFILES
from .environment import CONFIG, Runs, config_for
from .imitate import Examples, fit
from .student import TABLES, Choices, Encoder, Student
from .tactics import Tactics
from .turn import TurnSearch


@torch.no_grad()
def demonstrate(model, seeds, *, specialist=False, strategy=None):
    """Run a batch on the training side of the seed split and record actual moves."""
    if len(set(seeds)) != len(seeds) or any(seed & EVAL_BIT for seed in seeds):
        raise ValueError("Duplicate or evaluation seed")
    char = model.character
    games = Runs(len(seeds), 0, seeds, char)
    if specialist and strategy:
        raise ValueError("Choose one search teacher")
    teacher = strategy or ("specialist" if specialist else "search")
    if teacher not in ("specialist", "ascent", "adaptive", "search"):
        raise ValueError("Unknown search teacher")
    if teacher != "search":
        from .evaluate import SmallPolicy

        expert = SmallPolicy(games, model, teacher)
    else:
        encoder = model.encoder(games.schema)
        rules = Tactics(games.schema, char)
        search = TurnSearch(games)
    active = np.ones(len(seeds), dtype=bool)
    histories = [[] for _ in seeds]
    records = [None] * len(seeds)
    for _ in range(CONFIG["decision_cap"]):
        if teacher != "search":
            actions, _ = expert.actions(active)
        else:
            obs = games.observe()
            x = encoder(obs)
            logits, _ = model(x)
            actions = x.engine_actions(logits.argmax(1))
            rules.apply(obs, actions, logits, x, active, teaching=True)
            plans = search.plan(active)
            mask = plans >= 0
            actions[mask] = plans[mask]
        for i in np.flatnonzero(active):
            histories[i].append(int(actions[i]))
        step = games.step(actions)
        for i in np.flatnonzero(active & (step["terminated"] > 0)):
            records[i] = dict(
                character=char,
                seed=seeds[i],
                actions=histories[i],
                teacher=teacher,
                **games.result(i),
            )
            active[i] = False
        if not active.any():
            return records
    raise RuntimeError("Unfinished search demonstration")


def collect(path, character, episodes, seed, batch=64, *, specialist=False):
    name = "tactical.npz" if specialist else "student.npz"
    model = Student.load(Path("models/a20") / character / name, character)
    collect_from(path, model, "specialist" if specialist else "search", episodes, seed, batch)


def collect_from(path, model, strategy, episodes, seed, batch=64):
    """Replayable training demonstrations for a specific model and rule set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for start in range(0, episodes, batch):
            seeds = [
                int(train_seed(seed, 0, i)) for i in range(start, min(start + batch, episodes))
            ]
            for record in demonstrate(model, seeds, strategy=strategy):
                print(json.dumps(record, separators=(",", ":")), file=stream)
            stream.flush()


def examples(records, character, seen):
    """Recover observations by replay, excluding test runs and repeated games."""
    schema = Runs(1, 0, character=character).schema
    encoder = Encoder(schema, character, tactical=True)
    decisions = []
    labels = []
    for i in range(0, len(records), 16):
        batch = records[i : i + 16]
        seeds = []
        for record in batch:
            PROFILES[character].check(record)
            seed = record["seed"]
            if seed in seen or seed & EVAL_BIT:
                raise ValueError("Duplicate or evaluation seed")
            seen.add(seed)
            seeds.append(seed)
        actions = np.concatenate([r["actions"] for r in batch])
        if actions.dtype.kind not in "iu" or (actions < 0).any() or (actions >= 256).any():
            raise ValueError("Invalid search action")
        offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
        obs = schema.alloc_rows(len(actions), tables=TABLES)
        result = replay_games(
            config_for(character), seeds, actions, offsets, None, obs, num_threads=1
        )
        outcomes = [schema.enums["outcome"][j] for j in result["outcome"]]
        if (
            result["status"].any()
            or not result["terminated"].all()
            or result["truncated"].any()
            or not np.array_equal(result["t"], np.diff(offsets))
            or outcomes != [r["outcome"] for r in batch]
            or not obs["mask"][np.arange(len(actions)), actions].all()
        ):
            raise ValueError("Invalid search replay")
        x = encoder(obs)
        decisions.append(x)
        labels.append((x.actions == torch.from_numpy(actions)[:, None]).long().argmax(1))
    joined = Choices.cat(decisions)
    chosen = torch.cat(labels)
    return Examples(
        joined, chosen, torch.nn.functional.one_hot(chosen, joined.actions.size(1)).float()
    )


def learn(path, output, character, holdout, epochs, seed):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not 0 < holdout < len(records):
        raise ValueError("Need separate training and validation runs")
    torch.manual_seed(seed)
    seen = set()
    train = examples(records[:-holdout], character, seen)
    validation = examples(records[-holdout:], character, seen)
    return fit(train, validation, output, epochs, character, tactical=True)


def train_search(
    folder, character, seed, episodes, holdout, epochs, updates, reuse=False, *, specialist=False
):
    from .evaluate import summarize
    from .tune import tune

    if not 0 < holdout < episodes:
        raise ValueError("Need separate training and validation runs")
    path = folder / "games.jsonl"
    if not reuse:
        collect(path, character, episodes, seed, specialist=specialist)
    games = [json.loads(line) for line in path.read_text().splitlines()]
    if any(r.get("teacher", "search") != ("specialist" if specialist else "search") for r in games):
        raise ValueError("Incompatible search teacher")
    if [r["seed"] for r in games] != [int(train_seed(seed, 0, i)) for i in range(episodes)]:
        raise ValueError("Incomplete or incompatible search data")
    print("Search |", summarize(games))
    policy = folder / "bc.npz"
    learn(path, policy, character, holdout, epochs, 880)
    tune(policy, folder / "ppo.npz", 901, updates, 64, 32, character)
