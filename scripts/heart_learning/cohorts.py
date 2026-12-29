"""Extend the Watcher experiment to characters without a large witness catalog."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.seed_audit import read_rows
from stsbot.a20.heart_value import PRIOR, Search, ValueModel

from . import archive, battles, panels, teacher, trials
from .files import read, write


def saved(character):
    """The historical runs are for training only. Never count these as fresh starts."""
    base = Path("experiments")
    paths = {
        "silent": ["characters/ascent/silent.jsonl"],
        "defect": [
            "characters/ascent/defect.jsonl",
            "characters/adaptive/defect-win.jsonl",
            "defect-heart/merged20.jsonl.gz",
        ],
        "ironclad": ["ironclad/losses/hearts.jsonl", "ironclad/losses/records.jsonl.gz"],
    }
    seen = set()
    for name in paths[character]:
        path = base / name
        rows = (
            read_rows(path)
            if path.suffix == ".gz"
            else map(json.loads, path.read_text().splitlines())
        )
        for row in rows:
            if row["character"] != character or row["ascension"] != 20:
                raise ValueError("Incompatible saved game")
            seed = str(row["game_seed"])
            if row["floor"] < 56 or seed in seen:
                continue
            seen.add(seed)
            yield {
                "seed": seed,
                "index": row["index"],
                "baseline": row["actions"],
                "floor": row["floor"],
                "outcome": row["outcome"],
            }


def reference(source):
    player = battles.battles
    entry, _ = player.entrance(source)
    return {"source": source, "reference": player.play(entry, None)}


def harvest(source):
    player = battles.battles
    entry, baseline = player.entrance(source)
    control = player.play(entry, None)
    case = {"source": source, "reference": control, "wins": {}, "losses": [], "status": "open"}
    if control["stats"]["win"]:
        case["wins"]["public"] = control["moves"]
        if source["floor"] == 56:
            case["losses"].append(baseline)
        else:
            other = player.play(entry, ValueModel(player.game.character, PRIOR, Search()))
            if not other["stats"]["win"]:
                case["losses"].append(other["moves"])
    elif source["floor"] == 57:
        case["wins"]["baseline"] = baseline
        case["losses"].append(control["moves"])
    else:
        result, _ = teacher.discover((case, None, 72, 2))
        case.update(wins=result["wins"], losses=result["losses"], search=result)
    if case["wins"]:
        case["status"] = "win"
    return case


def load(root, character, workers, device, *, readonly=False):
    if character == "watcher":
        return archive.training(), archive.development()
    specs = {role: panels.plan(character, role) for role in ("train", "dev")}
    history = list(saved(character))
    seen = set()
    panels.reserve(seen, (s["seed"] for s in history))
    result = []
    with ProcessPoolExecutor(workers, initializer=battles.setup, initargs=(character,)) as pool:
        for split, operation in (("train", harvest), ("dev", reference)):
            spec = specs[split]
            panels.reserve(seen, panels.seeds(spec))
            folder = root / split
            if readonly or (folder / "cohort.json").exists():
                cases, stats = panels.inspect(folder, spec)
                if read(folder / "cohort.json") != stats:
                    raise ValueError("Changed character cohort")
            else:
                cases, _ = panels.collect(folder, spec, device)
            if split == "train":
                cases = [*history, *cases]
            path = folder / "reference.jsonl.gz"
            if readonly or path.exists():
                rows = read(path)
            else:
                rows = trials.cached(pool, operation, cases, folder / "reference")
                write(path, rows)
            if [r["source"] for r in rows] != cases:
                raise ValueError("Reference cohort changed")
            result.append({r["source"]["seed"]: r for r in rows})
    return tuple(result)
