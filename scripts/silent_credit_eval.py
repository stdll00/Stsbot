"""Evaluate opt-in Silent interventions, paired with the current published policy."""

import argparse
import gzip
import hashlib
import json
import math
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.ascension_search import entry
from scripts.model_versions import check_versions
from scripts.play_browser import play
from scripts.seed_pages import bundle_students
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_boss import boss_release, make_boss
from stsbot.a20.silent_credit import RewardView, recommend
from stsbot.a20.silent_lethal import make_lethal
from stsbot.cli import positive, seed_value

ROOT = Path("experiments/silent-credit")
ACTS = {
    "live": (),
    "city": (2,),
    "spire": (3,),
    "combat": (2, 3),
    "credit": (),
    "combined": (2, 3),
    "lethal": (),
    "spire_long": (3,),
    "spire_deep": (3,),
}
VERSION = "v1.17"
FORK = {"city": 33, "spire": 50, "spire_long": 50, "spire_deep": 50}


def fingerprint(weights):
    return hashlib.sha256(json.dumps(weights, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cleared(row):
    return row["act"] == 4 or (row["act"] == 3 and row["outcome"] == "VICTORY")


def stable(rows):
    """Require 256 distinct starts and a majority even at the 95% Wilson lower bound."""
    n = len(rows)
    if not n or len({r["game_seed"] for r in rows}) != n:
        raise ValueError("Expected distinct full runs")
    wins = sum(map(cleared, rows))
    p, z = wins / n, 1.96
    lower = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )
    return {
        "clears": wins,
        "episodes": n,
        "lower95": round(lower, 6),
        "promote": n >= 256 and lower > 0.5,
    }


def initialize(folder, weights):
    global directory, load, control, model, schema
    schema = Runs(1, 0, character="silent", ascension=0).schema
    model = weights
    directory = folder
    load = runpy.run_path(str(folder / "policy.py"))["load_policy"]
    control = check_versions()["models"]["silent"]
    if control["version"] != VERSION:
        raise ValueError(f"Expected the published Silent {VERSION} release")


def selected(obs, answer):
    priority = answer.get("keyGuard") or answer.get("rescue") or answer.get("search", {})
    action = priority.get("action", answer.get("guide"))
    return int(
        action if action is not None else np.flatnonzero(obs["mask"])[np.argmax(answer["scores"])]
    )


def intervene(arm, weights, counters):
    def wrap(game, policy):
        acts = ACTS[arm]
        decide = make_boss(game, policy, acts) if acts else policy
        lethal = make_lethal(game) if arm in ("combined", "combat", "lethal") else None
        rewards = RewardView(game.schema)
        tick = 0

        def predict(obs):
            nonlocal tick
            t = tick
            tick += 1
            answer = decide(obs)
            search = answer.get("search", {})
            if "silent_boss" in search:
                counters["boss"][search["silent_boss"] - 2] += 1
            if "keyGuard" in answer:
                return answer
            prior = selected(obs, answer)
            if weights is not None and obs["scalars"][rewards.s["decision_kind"]] == rewards.reward:
                row = rewards.describe({k: v[None] for k, v in obs.items()}, 0)
                if row:
                    action, gain = recommend(row, prior, weights)
                    if action != prior:
                        counters["cards"].append([t, prior, action, round(gain, 6)])
                        return {"guide": action}
            if lethal:
                # Search finished. Release its branches before asking for an isolated proof.
                if game.env.pool_live:
                    game.env.pool_clear()
                action = lethal(obs, prior)
                if action != prior:
                    counters["lethal"].append([t, prior, action])
                    return dict(answer, rescue={"action": action})
            return answer

        return predict

    return wrap


def first_credit_change(row, schema, weights):
    """A fixed reward rule cannot change any other screen before its first override."""
    view = RewardView(schema)
    n = len(row["actions"])
    obs = schema.alloc_rows(n, tables=("scalars", "cards", "mask", "relics"))
    check = replay_games(
        config_for("silent", ascension=row["ascension"]),
        [int(row["game_seed"])],
        row["actions"],
        [0, n],
        None,
        obs,
        num_threads=1,
    )
    if check["status"][0] or check["t"][0] != n or not check["terminated"][0]:
        raise ValueError("Invalid control")
    for t in np.flatnonzero(obs["scalars"][:, view.s["decision_kind"]] == view.reward):
        offer = view.describe(obs, t)
        prior = row["actions"][t]
        if offer and recommend(offer, prior, weights)[0] != prior:
            return int(t)
    return None


def run(job):
    arm, level, seed, index, before = job
    game_seed = int(eval_seed(seed, index))
    release = control
    counters = {}
    wrap = None
    if arm != "live":
        if ACTS[arm]:
            release = boss_release(control, ACTS[arm])
            if arm in ("spire_long", "spire_deep"):
                release["search"]["singleBoss"]["turns"] = 2 if arm == "spire_long" else 4
        counters = {"lethal": [], "cards": [], "boss": [0, 0]}
        wrap = intervene(arm, model if arm in ("credit", "combined") else None, counters)
    prefix = []
    start = FORK.get(arm, 0)
    if before is not None:
        if start and before["floor"] >= start:
            prefix = before["actions"][: entry(before, start, schema)]
        elif start or (arm == "credit" and first_credit_change(before, schema, model) is None):
            result = dict(before, variant=arm, interventions=counters)
            if arm == "credit":
                result["policy_sha256"] = fingerprint(model)
            return result
    stats, moves = play(
        game_seed,
        release,
        directory,
        load,
        "silent",
        ascension=level,
        wrap=wrap,
        prefix=prefix,
        start_floor=start,
    )
    if arm in ("credit", "combined"):
        stats["policy_sha256"] = fingerprint(model)
    return dict(
        character="silent",
        seed=seed,
        index=index,
        game_seed=str(game_seed),
        variant=arm,
        interventions=counters,
        actions=[a for _, a in moves],
        **stats,
    )


def read_shard(path, jobs, weights):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = list(map(json.loads, f))
    if len(rows) != len(jobs):
        raise ValueError(f"Incomplete shard {path}")
    digest = fingerprint(weights) if weights is not None else None
    for r, (arm, level, seed, index) in zip(rows, jobs, strict=True):
        if (
            (r["variant"], r["ascension"], r["seed"], r["index"]) != (arm, level, seed, index)
            or r["character"] != "silent"
            or r["version"] != VERSION
            or r["illegal_actions"]
            or r["start_floor"]
            or r["outcome"] in ("NONE", "ENGINE_ERROR", "UNIMPLEMENTED")
            or int(r["game_seed"]) != int(eval_seed(seed, index))
            or len(r["actions"]) != r["decisions"]
            or (arm in ("credit", "combined") and digest is None)
            or r.get("policy_sha256") != (digest if arm in ("credit", "combined") else None)
        ):
            raise ValueError(f"Incompatible shard {path}")
    return rows


def archive(root, arm, level, seed, n):
    return root / f"{arm}-a{level}-{seed}-{n}.jsonl.gz"


def panel(root, arm, level, seed, n, weights):
    jobs = [(arm, level, seed, i) for i in range(n)]
    return read_shard(archive(root, arm, level, seed, n), jobs, weights)


def evaluate(pool, args, weights, level, arm, *, run_game=run, parent=None):
    dest = archive(args.output, arm, level, args.seed, args.episodes)
    if dest.exists():
        return panel(args.output, arm, level, args.seed, args.episodes, weights)
    live = None
    if arm in FORK or arm == "credit":
        parent = "live"
    if parent and archive(args.output, parent, level, args.seed, args.episodes).exists():
        live = panel(args.output, parent, level, args.seed, args.episodes, None)
    out = args.output / arm
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for start in range(0, args.episodes, 32):
        path = out / f"a{level}-{args.seed}-{start:04d}.jsonl.gz"
        end = min(start + 32, args.episodes)
        jobs = [(arm, level, args.seed, i) for i in range(start, end)]
        if not path.exists():
            controls = live[start:end] if live else [None] * len(jobs)
            temp = path.with_suffix(".tmp")
            with gzip.open(temp, "wt", encoding="utf8") as f:
                for row in pool.map(
                    run_game, [(*j, r) for j, r in zip(jobs, controls, strict=True)]
                ):
                    print(json.dumps(row, separators=(",", ":")), file=f)
            temp.replace(path)
            print(arm, level, end, flush=True)
        records.extend(read_shard(path, jobs, weights))
    # Keep resumable chunks locally. Publish one deterministic archive per comparison.
    body = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(body.encode(), mtime=0))
    temp.replace(dest)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--arms", nargs="+", choices=ACTS, default=["live"])
    parser.add_argument("--episodes", type=positive, default=256)
    parser.add_argument("--seed", type=seed_value, default=681205)
    parser.add_argument("--workers", type=positive, default=6)
    parser.add_argument(
        "--ladder", action="store_true", help="Promote the combined policy one level at a time"
    )
    args = parser.parse_args()
    if args.ladder and "combined" not in args.arms:
        parser.error("--ladder requires the combined policy")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bundle_students(folder)
        weights = None
        if set(args.arms) & {"credit", "combined"}:
            weights = json.loads((args.output / "policy.json").read_text(encoding="utf8"))
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize, initargs=(folder, weights)
        ) as pool:
            for level in range(21):
                cohorts = {arm: evaluate(pool, args, weights, level, arm) for arm in args.arms}
                if not args.ladder:
                    break
                gate = stable(cohorts["combined"])
                print("A", level, gate, flush=True)
                if not gate["promote"]:
                    break


if __name__ == "__main__":
    main()
