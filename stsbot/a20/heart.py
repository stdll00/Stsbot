"""Play full transfer-policy runs and independently replay their action sequences."""

import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sts_env import eval_seed, replay_games, train_seed, vocab_names

from .backbone import Backbone
from .characters import DEFAULT, PROFILES
from .environment import CONFIG, Runs
from .evaluate import SmallPolicy, summarize
from .keys import KeyGuard
from .rescue import Rescue
from .student import Student
from .survival import Survival
from .teacher import prepare
from .transfer import GroupedHead, PolicyHead


def is_transfer(path, character):
    with np.load(path, allow_pickle=False) as weights:
        PROFILES[character].check(weights)
        return "dims" not in weights


def _init(root, path, character):
    global encoder, model
    if is_transfer(path, character):
        encoder = Backbone(root, character)
        with np.load(path, allow_pickle=False) as z:
            model = GroupedHead.load(z) if "groups" in z else PolicyHead.load(path, character)
    else:
        model = Student.load(path, character)
        encoder = model.encoder(Runs(1, 0, character=character).schema)


@torch.no_grad()
def select(obs, screen):
    legal = np.flatnonzero(obs["mask"])
    if len(legal) == 1:
        return int(legal[0])
    if isinstance(model, Student):
        choices = encoder({k: v[None] for k, v in obs.items()})
        logits, _ = model(choices)
        return int(choices.engine_actions(logits.argmax(1))[0])
    ids, context, moves = encoder(obs)
    if not np.array_equal(ids, legal):
        raise ValueError("Encoder and engine disagree on legal actions")
    if isinstance(model, GroupedHead):
        combat = obs["scalars"][encoder.net.col["scalars"]["turn"]] > 0
        return model.pick(screen, context, moves, ids, combat)
    return model.pick(screen, context, moves, ids)


def for_game(game, strategy):
    if strategy == "none":
        return select
    if strategy in ("rescue", "defend", "survival"):
        if game.character != "ironclad":
            raise ValueError("Rescue is only available for Ironclad")
        if strategy == "survival":
            return Survival(game, select)
        return Rescue(game, select, search=strategy == "rescue")
    if strategy == "keys":
        guard = KeyGuard(game.schema)
        return lambda obs, screen: guard.choose(obs, screen, select)
    if strategy == "intervention":
        raise ValueError("Retrospective interventions are replay-only")
    if not isinstance(model, Student):
        raise TypeError("Turn assists require a small policy")
    return SmallPolicy(game, model, strategy).single


def run(seed, index, policy, character=DEFAULT, *, training=False):
    return _run(seed, index, character, lambda _game: policy, training=training)


def terminal_result(game, slot, state, step):
    """Read keys before the engine resets the slot, and outcome from the terminal step."""
    schema = game.schema
    keys = [schema.col("scalars", f"{color}_key") for color in ("ruby", "emerald", "sapphire")]
    result = game.result(slot)
    encounter = int(step["ep_stats"][slot, schema.col("ep_stats", "last_encounter_id")])
    last = vocab_names()["encounter"][encounter - 1] if encounter else ""
    key_count = int(state[keys].sum())
    if result["heart_killed"] and not (
        result["act"] == 4
        and result["outcome"] == "VICTORY"
        and key_count == 3
        and last == "The Heart"
    ):
        raise RuntimeError(f"Inconsistent Heart result in slot {slot}")
    return dict(**result, keys=key_count, last_encounter=last)


def _run(seed, index, character, bind, *, training=False):
    game_seed = int(train_seed(seed, 0, index) if training else eval_seed(seed, index))
    game = Runs(1, seed, [game_seed], character)
    policy = bind(game)
    schema = game.schema
    screen = schema.col("scalars", "decision_kind")
    actions = []
    for _ in range(CONFIG["decision_cap"]):
        obs = {k: v[0] for k, v in game.observe().items()}
        state = obs["scalars"]
        action = policy(obs, int(state[screen]))
        if type(action) is not int or not 0 <= action < len(obs["mask"]) or not obs["mask"][action]:
            raise ValueError(f"Invalid action {action} at decision {len(actions)}")
        actions.append(action)
        step = game.step([action])
        if not step["terminated"][0]:
            continue
        return dict(
            character=character,
            seed=seed,
            index=index,
            game_seed=game_seed,
            **({"seed_stream": "train"} if training else {}),
            **terminal_result(game, 0, state, step),
            actions=actions,
        )
    raise RuntimeError("Run exceeded the configured decision limit")


def _play(task):
    seed, index, character, strategy = task
    record = _run(seed, index, character, lambda game: for_game(game, strategy))
    if strategy != "none":
        record["strategy"] = strategy
    return record


def evaluate(
    root, path, output, seed, start, episodes, workers, character=DEFAULT, strategy="none"
):
    if is_transfer(path, character):
        if strategy not in ("none", "keys", "rescue", "defend", "survival"):
            raise ValueError("Turn assists require a small policy")
        prepare(root, character)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(seed, i, character, strategy) for i in range(start, start + episodes)]
    records = []
    with (
        ProcessPoolExecutor(
            max_workers=min(episodes, workers), initializer=_init, initargs=(root, path, character)
        ) as pool,
        output.open("w") as f,
    ):
        for r in pool.map(_play, tasks):
            r["model_sha256"] = fingerprint
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            records.append(r)
            print(
                f"index={r['index']} floor={r['floor']} hp={r['hp']} "
                f"heart={r['heart_killed']} outcome={r['outcome']}",
                flush=True,
            )
    print(summarize(records))


def replay(record):
    actions = iter(record["actions"])
    actual = run(
        record["seed"],
        record["index"],
        lambda *_: next(actions, None),
        record["character"],
        training=record.get("seed_stream") == "train",
    )
    if any(actual[k] != record[k] for k in actual):
        raise ValueError(f"Replay mismatch at index {record['index']}")
    del actual["actions"]
    return actual


def trace_ironclad(record, schema, tables):
    """Reconstruct public observations for a complete, legal Ironclad recording."""
    actions = np.asarray(record["actions"], dtype=np.int32)
    obs = schema.alloc_rows(len(actions), tables=["scalars", "mask", *tables])
    check = replay_games(
        CONFIG, [record["game_seed"]], actions, [0, len(actions)], None, obs, num_threads=1
    )
    if (
        record["character"] != "ironclad"
        or check["status"][0]
        or check["t"][0] != len(actions)
        or not check["terminated"][0]
        or check["truncated"][0]
        or schema.enums["outcome"][check["outcome"][0]] != record["outcome"]
        or not obs["mask"][np.arange(len(actions)), actions].all()
    ):
        raise ValueError(f"Replay mismatch at {record['index']}")
    return obs


def read_records(paths, model=None, seed=None, start=0, episodes=None, character=None):
    records = []
    for path in paths:
        with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
            records.extend(json.loads(line) for line in stream)
    records.sort(key=lambda r: r["index"])
    if not records or len({r["index"] for r in records}) != len(records):
        raise ValueError("Empty or duplicate evaluation indices")
    if episodes is not None and [r["index"] for r in records] != list(
        range(start, start + episodes)
    ):
        raise ValueError("Evaluation indices do not cover the requested range")
    expected = (
        hashlib.sha256(model.read_bytes()).hexdigest() if model else records[0]["model_sha256"]
    )
    profile = PROFILES[character or records[0]["character"]]
    for record in records:
        profile.check(record)
    strategies = {r.get("strategy", "none") for r in records}
    if len(strategies) != 1 or not strategies <= {
        "none",
        "basic",
        "rules",
        "search",
        "expedition",
        "specialist",
        "ascent",
        "adaptive",
        "defect-act1",
        "deep",
        "keys",
        "rescue",
        "defend",
        "survival",
        "intervention",
    }:
        raise ValueError("Mixed or unknown strategies")
    master = records[0]["seed"] if seed is None else seed
    if any(r["model_sha256"] != expected or r["seed"] != master for r in records):
        raise ValueError("Model fingerprint or evaluation seed mismatch")
    if any(r["game_seed"] != int(eval_seed(master, r["index"])) for r in records):
        raise ValueError("Invalid game seed")
    return records


def verify(paths, output, model=None, seed=None, start=0, episodes=None, character=None):
    records = read_records(paths, model, seed, start, episodes, character)
    rows = [replay(record) for record in records]
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if len(rows) == 1:
        print(json.dumps(rows[0]))
    print(summarize(rows))
