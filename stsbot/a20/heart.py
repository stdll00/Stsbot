"""Play full transfer-policy runs and independently replay their action sequences."""

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sts_env import eval_seed, vocab_names

from .backbone import Backbone
from .environment import CONFIG, Runs
from .evaluate import summarize
from .teacher import prepare
from .transfer import PolicyHead


def _init(root, path):
    global backbone, model
    backbone = Backbone(root)
    model = PolicyHead.load(path)


def select(obs, screen):
    legal = np.flatnonzero(obs["mask"])
    if len(legal) == 1:
        return int(legal[0])
    ids, context, moves = backbone(obs)
    if not np.array_equal(ids, legal):
        raise ValueError("Encoder and engine disagree on legal actions")
    return model.pick(screen, context, moves, ids)


def run(seed, index, policy):
    game_seed = int(eval_seed(seed, index))
    game = Runs(1, seed, [game_seed])
    schema = game.schema
    screen = schema.col("scalars", "decision_kind")
    keys = [schema.col("scalars", f"{color}_key") for color in ("ruby", "emerald", "sapphire")]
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
        result = game.result(0)
        encounter = int(step["ep_stats"][0, schema.col("ep_stats", "last_encounter_id")])
        last = vocab_names()["encounter"][encounter - 1] if encounter else ""
        key_count = int(state[keys].sum())
        if result["heart_killed"] and not (
            result["act"] == 4
            and result["outcome"] == "VICTORY"
            and key_count == 3
            and last == "The Heart"
        ):
            raise RuntimeError(f"Inconsistent Heart result for index {index}")
        return dict(
            character=CONFIG["sts"]["character"],
            seed=seed,
            index=index,
            game_seed=game_seed,
            **result,
            keys=key_count,
            last_encounter=last,
            actions=actions,
        )
    raise RuntimeError("Run exceeded the configured decision limit")


def _play(task):
    return run(*task, select)


def evaluate(root, path, output, seed, start, episodes, workers):
    prepare(root)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(seed, i) for i in range(start, start + episodes)]
    records = []
    with (
        ProcessPoolExecutor(
            max_workers=min(episodes, workers), initializer=_init, initargs=(root, path)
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
    actual = run(record["seed"], record["index"], lambda *_: next(actions, None))
    if any(actual[k] != record[k] for k in actual):
        raise ValueError(f"Replay mismatch at index {record['index']}")
    del actual["actions"]
    return actual


def verify(paths, output, model=None, seed=None, start=0, episodes=None):
    records = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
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
    master = records[0]["seed"] if seed is None else seed
    if any(r["model_sha256"] != expected or r["seed"] != master for r in records):
        raise ValueError("Model fingerprint or evaluation seed mismatch")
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
