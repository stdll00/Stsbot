"""Fixed, disjoint Neow streams shared by both players up to the first Heart decision."""

import hashlib
import time
from collections import Counter
from concurrent.futures import as_completed
from functools import partial
from math import isfinite
from pathlib import Path

import torch
from sts_env import EVAL_BIT, eval_seed, train_seed

from scripts.model_versions import MODELS
from scripts.seed_audit import RESERVED, read_rows
from scripts.watcher_fresh import PLAN, block_tag, check_terminal, generate, save
from scripts.watcher_fresh_battles import check_start, entrances
from stsbot.a20 import heart

from . import battles, routes
from .batch import BatchProgress
from .files import digest, read, write
from .trials import commit

ARCHIVE = Path("experiments/heart-learning")
SPLITS = ("train", "dev", "validation", "final")


def plan(character, split, attempt=1):
    if split not in SPLITS or attempt < 1:
        raise ValueError("Unknown split or attempt")
    if character == "watcher" and attempt == 1 and split in ("validation", "final"):
        return read(ARCHIVE / f"{split}.json")
    # Later release attempts never go back to a previous panel. Derive the next
    # stream from its role and ordinal, independently of any measured outcome.
    master = int(digest(["heart-learning-v1", character, split, attempt])[:15], 16) | (1 << 61)
    sizes = (65536, 65536, 131072, 524288)
    if character == "ironclad":
        sizes = (128, 128, 256, 1024)
    return {
        "character": character,
        "ascension": 20,
        "split": split,
        **({"seed_stream": "train"} if split == "train" else {}),
        "master": str(master),
        "n": sizes[SPLITS.index(split)],
        "block": 16 if character == "ironclad" else 8192,
        "width": 1 if character == "ironclad" else 384,
        "threads": 1 if character == "ironclad" else 3,
        "device": "cpu" if character == "ironclad" else "cuda",
        "model_sha256": hashlib.sha256(MODELS[character].read_bytes()).hexdigest(),
        "model": MODELS[character].name
        + (" + survival" if character == "ironclad" else " + KeyGuard"),
    }


def seeds(spec):
    routes.validate(spec)
    if spec["ascension"] != 20 or min(spec[k] for k in ("n", "width", "threads", "block")) < 1:
        raise ValueError("Expected complete A20H starts")
    model = MODELS[spec["character"]]
    if hashlib.sha256(model.read_bytes()).hexdigest() != spec["model_sha256"]:
        raise ValueError("Different pre-Heart model")
    master = int(spec["master"])
    if spec.get("split") == "train":
        if spec.get("seed_stream") != "train":
            raise ValueError("Unmarked training stream")
        return [int(train_seed(master, 0, i)) for i in range(spec["n"])]
    return [int(eval_seed(master, i)) for i in range(spec["n"])]


def reserve(seen, group):
    """Compare actual game seeds, also ignoring the engine's evaluation flag."""
    for seed in group:
        value = int(seed) & (EVAL_BIT - 1)
        if value in seen:
            raise ValueError("Repeated game seed across splits or attempts")
        seen.add(value)


def check_reserved(fresh):
    """Exclude earlier evaluation games even if a new training stream clears its flag."""
    if not fresh:
        return
    for master, size in RESERVED.items():
        if any(int(eval_seed(master, i)) & (EVAL_BIT - 1) in fresh for i in range(size)):
            raise ValueError("Overlap with reserved evaluation")


def check_splits(
    character, training, development, plans, *, historical=True, additions=(), extensions=()
):
    seen = set()
    held = set()
    if historical and character == "watcher":
        reserve(seen, training)
        old = read(PLAN)
        previous = seeds(old)
        if not set(map(int, development)) <= set(previous):
            raise ValueError("Incorrect historical development panel")
        reserve(seen, previous)
        pilot = old["excluded_pilot"]
        reserve(seen, (eval_seed(int(pilot["master"]), i) for i in range(pilot["n"])))
    elif historical:
        # Include every earlier start, not just those that reached the Heart.
        if character == "silent":
            reserve(seen, routes.draft_starts())
            reserve(seen, routes.boss_starts())
            reserve(seen, routes.deck_pilot())
            reserve(seen, routes.prior_silent_panels())
        for split, present in (("train", training), ("dev", development)):
            group = seeds(plan(character, split))
            if split == "train":
                extras = set(map(int, present)) - set(group)
                reserve(seen, extras)
            elif not set(map(int, present)) <= set(group):
                raise ValueError("Unregistered development seed")
            reserve(seen, group)
            held.update(s & (EVAL_BIT - 1) for s in group)
    else:
        reserve(seen, training)
        reserve(seen, development)
    for spec in additions:
        if spec["split"] != "train" or spec["character"] != character:
            raise ValueError("Incorrect additional training stream")
        group = seeds(spec)
        reserve(seen, group)
        held.update(s & (EVAL_BIT - 1) for s in group)
    for spec in extensions:
        if spec["split"] != "dev" or spec["character"] != character:
            raise ValueError("Incorrect additional development stream")
        group = seeds(spec)
        reserve(seen, group)
        held.update(s & (EVAL_BIT - 1) for s in group)
    for pair in plans:
        for split in ("validation", "final"):
            spec = pair[split]
            if spec["split"] != split or spec["character"] != character:
                raise ValueError("Incorrect evaluation role or character")
            group = seeds(spec)
            reserve(seen, group)
            held.update(s & (EVAL_BIT - 1) for s in group)
    if historical:
        check_reserved(held)


@torch.inference_mode()
def ironclad(spec, group, start):
    """Use the repository's grouped, survival-assisted player for the common prefix."""
    heart._init(battles.TEACHER, MODELS["ironclad"], "ironclad")
    for i, seed in enumerate(group, start):
        run = heart._run(
            int(spec["master"]),
            i,
            "ironclad",
            lambda game: heart.for_game(game, "survival"),
            training=spec["split"] == "train",
        )
        if seed != run["game_seed"]:
            raise ValueError("Ironclad stream changed")
        row = {
            "index": i,
            "floor": run["floor"],
            "outcome": run["outcome"],
            "steps": len(run["actions"]),
        }
        check_terminal(row["floor"] >= 56, row["floor"], row["outcome"], run["heart_killed"])
        if row["floor"] >= 56:
            row.update(seed=str(seed), baseline=run["actions"])
        elif row["outcome"] == "VICTORY":
            row["act3"] = run["actions"]
        yield row


def independent_starts(spec, group, start, path):
    """Ironclad starts are independent. Checkpoint each completed game in the worker."""
    binding = digest([spec, start, group])
    rows, spent = [], 0.0
    if path.is_file():
        header, *rows = read(path)
        spent = header["seconds"]
        if (
            header["binding"] != binding
            or header["rows"] != digest(rows)
            or not isfinite(spent)
            or spent < 0
            or len(rows) > len(group)
        ):
            raise ValueError("Different independent start checkpoint")
        for i, row in enumerate(rows):
            check_start(group[i], row, start + i)
    if len(rows) < len(group):
        began = time.perf_counter()
        for row in ironclad(spec, group[len(rows) :], start + len(rows)):
            if len(rows) == len(group):
                raise ValueError("Unexpected independent Neow start")
            check_start(group[len(rows)], row, start + len(rows))
            rows.append(row)
            header = {
                "binding": binding,
                "rows": digest(rows),
                "seconds": spent + (time.perf_counter() - began),
            }
            write(path, [header, *rows])
        spent += time.perf_counter() - began
    if len(rows) != len(group):
        raise ValueError("Incomplete Neow block")
    return start, rows, spent


def generate_block(job, *, cache=None):
    spec, device, start, group = job
    begin = time.perf_counter()
    character = spec["character"]
    route = spec.get("training_route")
    progress = None
    if route == "combined":
        rows = routes.collect(spec, group, start)
    elif character == "ironclad":
        if cache is not None:
            return independent_starts(spec, group, start, cache / f"{start:06d}.jsonl.gz")
        rows = ironclad(spec, group, start)
    else:
        guards = {"protect": routes.DefectGuard, "deck": routes.SilentDeckGuard}
        extra = {"training_guard": guards[route]} if route in guards else {}
        if cache is not None:
            progress = BatchProgress(cache / f"{start:06d}.jsonl.gz", spec, device, start, group)
            extra["progress"] = progress
        rows = generate(
            spec, device, group, start, character=character, model_path=MODELS[character], **extra
        )
    rows = sorted(rows, key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(start, start + len(group))):
        raise ValueError("Incomplete Neow block")
    resumed = progress.previous if progress is not None else 0
    return start, rows, resumed + (time.perf_counter() - begin)


def produce(jobs, pool, *, cache=None):
    run_block = partial(generate_block, cache=cache)
    if pool is None:
        yield from map(run_block, jobs)
        return
    # Each CPU worker retains the planned block shape and thread count.
    # Save finished blocks immediately even when an earlier game takes longer.
    pending = [pool.submit(run_block, job) for job in jobs]
    try:
        for future in as_completed(pending):
            yield future.result()
    finally:
        for future in pending:
            future.cancel()


def stage(folder, spec, device, *, pool=None):
    """Save complete unselected batches without opening them for comparison."""
    if spec["character"] == "ironclad" or spec.get("training_route") == "combined":
        device = "cpu"
    else:
        # GPU batches have a fixed shape and must not share a device across workers.
        pool = None
    if (folder / "runs.jsonl.gz").exists() and not (folder / "plan.json").is_file():
        raise ValueError("Unbound panel data")
    commit(folder / "plan.json", {**spec, "device": device})
    game_seeds = seeds(spec)
    destination = folder / "runs.jsonl.gz"
    timing = folder / "elapsed.json"
    cache = folder / ("blocks-" + block_tag(spec, device))
    cache.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        torch.set_num_threads(1)
        paths = {}
        jobs = []
        previous = read(timing) if timing.exists() else {"seconds": 0}
        for start in range(0, spec["n"], spec["block"]):
            path = cache / f"{start:06d}.jsonl.gz"
            paths[start] = path
            if not path.exists():
                jobs.append((spec, device, start, game_seeds[start : start + spec["block"]]))
        completed = spec["n"] - sum(len(job[-1]) for job in jobs)
        worker_seconds = previous.get("worker_seconds", previous["seconds"])
        begin = time.perf_counter()
        batched = spec["character"] != "ironclad" and spec.get("training_route") != "combined"
        checkpoints = cache / ("live" if batched else "independent")
        for start, rows, cost in produce(jobs, pool, cache=checkpoints):
            save(rows, paths[start])
            worker_seconds += cost
            # A serial network batch carries elapsed time from interrupted
            # segments. Independent CPU games can overlap in wall time.
            elapsed = (
                worker_seconds if batched else previous["seconds"] + (time.perf_counter() - begin)
            )
            totals = {"seconds": elapsed}
            if spec["character"] == "ironclad" or spec.get("training_route") == "combined":
                totals["worker_seconds"] = worker_seconds
            write(timing, totals)
            (checkpoints / f"{start:06d}.jsonl.gz").unlink(missing_ok=True)
            completed += len(rows)
            print(spec["split"], completed, "/", spec["n"], flush=True)
        save((r for path in paths.values() for r in read_rows(path)), destination)


def collect(folder, spec, device, *, pool=None):
    """Resume by complete batches with the same seeds, model, batch shape and device."""
    stage(folder, spec, device, pool=pool)
    cases, stats = inspect(folder, spec)
    commit(folder / "cohort.json", stats)
    return cases, stats


def inspect(folder, spec):
    """Audit a saved panel without generating any missing starts."""
    bound = read(folder / "plan.json")
    routes.validate(bound)
    if bound != {**spec, "device": bound["device"]}:
        raise ValueError("Different generation settings")
    destination = folder / "runs.jsonl.gz"
    cases = list(entrances(destination, seeds(spec), 0))
    levels = Counter()
    calls = 0
    route = spec.get("training_route")
    forecasts = samples = simulated = reviews = changed = 0
    for row in read_rows(destination):
        levels[row["floor"]] += 1
        calls += row["steps"]
        if route in ("protect", "deck"):
            if (
                not 0 <= row.get("changed_actions", -1) <= row.get("reviews", -1) <= row["steps"]
                or row.get("simulated_steps", -1) < 0
                or (row["simulated_steps"] and not row["reviews"])
                or (route == "deck" and row["simulated_steps"] != 0)
                or (route == "protect" and row["changed_actions"] and not row["simulated_steps"])
                or (route == "protect" and row["reviews"] and row["floor"] < min(routes.FLOORS))
            ):
                raise ValueError("Incomplete training rescue costs")
            reviews += row["reviews"]
            changed += row["changed_actions"]
            simulated += row["simulated_steps"]
        elif route == "combined":
            boundary = row["index"] % spec["block"] == 0
            if (
                boundary != ("block_simulated_steps" in row)
                or row.get("block_simulated_steps", 0) < 0
                or not 0 <= row["forecasts"] <= row["samples"]
            ):
                raise ValueError("Incomplete training route costs")
            forecasts += row["forecasts"]
            samples += row["samples"]
            simulated += row.get("block_simulated_steps", 0)
    if simulated < samples:
        raise ValueError("Missing training route decisions")
    if sum(levels.values()) != spec["n"]:
        raise ValueError("Incomplete panel")
    timing = read(folder / "elapsed.json")
    stats = {
        "n": spec["n"],
        "calls": calls,
        "seconds": timing["seconds"],
        **({"worker_seconds": timing["worker_seconds"]} if "worker_seconds" in timing else {}),
        "reached": {
            str(k): sum(v for floor, v in levels.items() if floor >= k)
            for k in (17, 34, 50, 51, 55, 56)
        },
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    if route in ("protect", "deck"):
        stats.update(
            training_route=route,
            reviews=reviews,
            changed_actions=changed,
            simulated_steps=simulated,
        )
    elif route == "combined":
        stats.update(
            training_route=spec["training_route"],
            forecasts=forecasts,
            forecast_samples=samples,
            simulated_steps=simulated,
        )
    return cases, stats
