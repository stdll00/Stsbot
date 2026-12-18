"""Build the static decision explorer from the checked-in paired experiments."""

import base64
import csv
import json
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, layout

from stsbot.a20 import heart
from stsbot.a20.discover import paired_stats
from stsbot.a20.environment import CONFIG, Runs
from stsbot.a20.review import V, describe, snapshot
from stsbot.a20.student import LAYOUT
from stsbot.a20.teacher import prepare
from stsbot.a20.transfer import TIE

SOURCE = Path("experiments/ironclad")
MODEL = Path("models/a20/transfer.npz")
TEACHER = Path("runs/a20/teacher")
OUT = Path("runs/pages")
SEED = 2026


def read(name):
    with (SOURCE / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def experiments():
    for group in ("confirmation", "all", "acquired"):
        trials = defaultdict(list)
        for row in read(group + "-trials"):
            trials[int(row["rank"])].append(
                {
                    k: int(v)
                    for k, v in row.items()
                    if k not in ("first", "other", "incoming", "chose_first")
                }
            )
        for row in read(group):
            threat = row["incoming"] == "True"
            rank = int(row.get("rank", threat))
            cases = trials.pop(rank)
            stats = paired_stats(cases)
            if len(cases) != int(row.get("eligible") or row["confirmation_n"]) or any(
                float(row[key]) != value for key, value in stats.items()
            ):
                raise ValueError(f"Summary mismatch for {group} {rank}")
            yield (
                {
                    "id": f"{group}-{rank}",
                    "act": int(row["act"]),
                    "incoming": threat,
                    "cards": [
                        row.get("first") or row["preferred"],
                        row.get("other") or row["alternative"],
                    ],
                    "selected": int(row.get("selected") or row["confirmation"]),
                    **stats,
                    "cases": [],
                },
                cases,
            )
        if trials:
            raise ValueError(f"Unmatched trials for {group}")


def frame(game, vectors):
    obs = snapshot(game)
    schema = game.schema

    def value(name):
        return int(obs["scalars"][schema.col("scalars", name)])

    screen = value("decision_kind")
    ids, context, moves = heart.encoder(obs)
    if not np.array_equal(ids, np.flatnonzero(obs["mask"])):
        raise ValueError("Missing legal move")
    action = heart.model.pick(screen, context, moves, ids)
    offset = len(vectors) // 4
    for tensor in (context, moves):
        vectors.extend(tensor.astype("<f4", copy=False).tobytes())
    enemies = [
        [V["monster"][m[0]], int(m[schema.col("monsters", "hp")])]
        for m in obs["monsters"]
        if m[schema.col("monsters", "card_targetable")]
    ]
    return {
        **{
            key: value(key)
            for key in ("turn", "floor", "hp", "max_hp", "energy", "block", "incoming_max")
        },
        "enemies": enemies,
        "hand": [V["card"][r[0]] + ("+" if r[4] else "") for r in obs["cards"][:10] if r[0]],
        "screen": screen,
        "offset": offset,
        "options": [[int(i), describe(obs, i), layout.VERBS[LAYOUT["verb"][i]]] for i in ids],
        "pick": action,
    }


def branch(game, action, vectors):
    steps = []
    schema = game.schema
    for _ in range(CONFIG["decision_cap"]):
        out = game.step([action])
        done = out["terminated"][0]
        if done or any(
            out["events"][0, schema.col("events", k)] for k in ("combat_won", "escaped")
        ):
            hp = (
                game.result(0)["hp"]
                if done
                else int(out["scalars"][0, schema.col("scalars", "hp")])
            )
            return steps, hp
        step = frame(game, vectors)
        steps.append(step)
        action = step["pick"]
    raise ValueError("Fight exceeded decision limit")


def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def export_case(pair, row, prefix):
    index, step = row["index"], row["step"]
    vectors = bytearray()
    fight = {"actions": [], "branches": []}
    for side, key in enumerate(("preferred", "alternative")):
        game = Runs(1, SEED, [int(eval_seed(SEED, index))])
        for action in prefix[:step]:
            if game.step([action])["terminated"][0]:
                raise ValueError("Unexpected end of run")
        if not side:
            first = fight["start"] = frame(game, vectors)
            names = {a: name.split(">")[0] for a, name, _ in first["options"]}
        action = row[key + "_action"]
        if names[action] != pair["cards"][side]:
            raise ValueError(f"Different opening at index {index}, step {step}")
        fight["actions"].append(action)
        steps, hp = branch(game, action, vectors)
        if hp != row[key + "_hp"]:
            raise ValueError(f"Different final HP at {index}, step {step}, {key}: {hp}")
        fight["branches"].append(steps)
    if first["pick"] not in fight["actions"] or first["pick"] != prefix[step]:
        raise ValueError(f"Different bot decision at {index}, step {step}")
    fight["vectors"] = base64.b64encode(vectors).decode("ascii")
    write_json(OUT / "cases" / f"{pair['id']}-{index}.json", fight)
    return {
        "index": index,
        "floor": first["floor"],
        "enemy": first["enemies"][0][0],
        "hp": [row["preferred_hp"], row["alternative_hp"]],
        "choice": fight["actions"].index(first["pick"]),
    }


def initialize():
    torch.set_num_threads(1)
    heart._init(TEACHER, MODEL, "ironclad")


def export_run(job):
    index, items, prefix = job
    if prefix is None:
        # The additional confirmation set stores decisions but not the prefixes.
        game = Runs(1, SEED, [int(eval_seed(SEED, index))])
        prefix = []
        for _ in range(max(row["step"] for _, row in items) + 1):
            obs = snapshot(game)
            a = heart.select(obs, int(obs["scalars"][game.schema.col("scalars", "decision_kind")]))
            prefix.append(a)
            if game.step([a])["terminated"][0]:
                break
    return [(pair["id"], export_case(pair, row, prefix)) for pair, row in items]


def main():
    prepare(TEACHER)
    records = heart.read_records([SOURCE / "records.jsonl"], MODEL, seed=SEED)
    prefixes = {r["index"]: r["actions"] for r in records}
    (OUT / "cases").mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.mjs", "policy.mjs", "icons.svg"):
        shutil.copyfile(Path("web") / name, OUT / name)
    shutil.copyfile(TEACHER / "LICENSE", OUT / "Apotheosis-LICENSE.txt")
    with np.load(MODEL, allow_pickle=False) as model, (OUT / "policy.bin").open("wb") as output:
        for name in ("base", "center", "adjust.0.weight", "adjust.1.weight"):
            output.write(model[name].astype("<f4").tobytes())

    pairs = []
    jobs = defaultdict(list)
    for pair, cases in experiments():
        pairs.append(pair)
        for row in cases:
            jobs[row["index"]].append((pair, row))
    groups = {pair["id"]: pair for pair in pairs}
    tasks = [(i, items, prefixes.get(i)) for i, items in sorted(jobs.items())]
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        for count, results in enumerate(pool.map(export_run, tasks), 1):
            for key, case in results:
                groups[key]["cases"].append(case)
            if count % 25 == 0:
                print(f"Verified {count}/{len(tasks)} runs", flush=True)
    for pair in pairs:
        if sum(c["choice"] == 0 for c in pair["cases"]) != pair["selected"]:
            raise ValueError(f"Different opening frequency for {pair['id']}")
    write_json(OUT / "experiments.json", {"seed": SEED, "tie": TIE, "pairs": pairs})
    print(f"Built {len(pairs)} comparisons in {OUT}")


if __name__ == "__main__":
    main()
