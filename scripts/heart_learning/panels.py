"""Fixed, disjoint Neow streams shared by both players up to the first Heart decision."""

import hashlib
import time
from collections import Counter
from pathlib import Path

import torch
from sts_env import EVAL_BIT, eval_seed, train_seed

from scripts.model_versions import MODELS
from scripts.seed_audit import RESERVED, read_rows
from scripts.watcher_fresh import PLAN, block_tag, check_terminal, generate, save
from scripts.watcher_fresh_battles import entrances
from stsbot.a20 import heart

from . import battles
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


def check_splits(character, training, development, plans, *, historical=True, additions=()):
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


def stage(folder, spec, device):
    """Save complete unselected batches without opening them for comparison."""
    if spec["character"] == "ironclad":
        device = "cpu"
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
        paths = []
        elapsed = read(timing)["seconds"] if timing.exists() else 0
        for start in range(0, spec["n"], spec["block"]):
            path = cache / f"{start:06d}.jsonl.gz"
            group = game_seeds[start : start + spec["block"]]
            if not path.exists():
                begin = time.perf_counter()
                character = spec["character"]
                rows = (
                    ironclad(spec, group, start)
                    if character == "ironclad"
                    else generate(
                        spec,
                        device,
                        group,
                        start,
                        character=character,
                        model_path=MODELS[character],
                    )
                )
                save(sorted(rows, key=lambda r: r["index"]), path)
                elapsed += time.perf_counter() - begin
                write(timing, {"seconds": elapsed})
                print(spec["split"], start + len(group), "/", spec["n"], flush=True)
            paths.append(path)
        save((r for path in paths for r in read_rows(path)), destination)


def collect(folder, spec, device):
    """Resume by complete batches with the same seeds, model, batch shape and device."""
    stage(folder, spec, device)
    cases, stats = inspect(folder, spec)
    commit(folder / "cohort.json", stats)
    return cases, stats


def inspect(folder, spec):
    """Audit a saved panel without generating any missing starts."""
    bound = read(folder / "plan.json")
    if bound != {**spec, "device": bound["device"]}:
        raise ValueError("Different generation settings")
    destination = folder / "runs.jsonl.gz"
    cases = list(entrances(destination, seeds(spec), 0))
    levels = Counter()
    calls = 0
    for row in read_rows(destination):
        levels[row["floor"]] += 1
        calls += row["steps"]
    if sum(levels.values()) != spec["n"]:
        raise ValueError("Incomplete panel")
    stats = {
        "n": spec["n"],
        "calls": calls,
        "seconds": read(folder / "elapsed.json")["seconds"],
        "reached": {
            str(k): sum(v for floor, v in levels.items() if floor >= k)
            for k in (17, 34, 50, 51, 55, 56)
        },
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    return cases, stats
