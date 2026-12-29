"""Extend the Watcher experiment to characters without a large witness catalog."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.seed_audit import read_rows
from stsbot.a20.heart_value import PRIOR, Search, ValueModel

from . import archive, battles, panels, teacher, trials
from .files import read, write
from .research import inherited, leader, learning_parent, propose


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


def additions(history):
    return [r["proposal"]["supply"] for r in history if "supply" in r["proposal"]]


def replenish(
    folder, pool, initial, train, dev, character, history, used, batch, *, device=None, plans=()
):
    """After exhausting a cohort, collect a fresh training stream, never an evaluation.

    Only call this when no unused, potentially winnable losses remain. Without
    a device, audit an existing stream without generating new games or labels.
    """
    previous = additions(history)
    spec = panels.plan(character, "train", len(previous) + 2)
    panels.check_splits(character, initial, dev, plans, additions=[*previous, spec])
    path = folder / "supply"
    reference_file = path / "reference.jsonl.gz"
    if device is None or reference_file.exists():
        cases, stats = panels.inspect(path, spec)
        if read(path / "cohort.json") != stats:
            raise ValueError("Training cohort changed")
        rows = read(reference_file)
    else:
        cases, _ = panels.collect(path, spec, device, pool=pool)
        rows = trials.cached(pool, harvest, cases, path / "reference")
        write(reference_file, rows)
    if [r["source"] for r in rows] != cases:
        raise ValueError("Mismatched training supply")
    extra = {row["source"]["seed"]: row for row in rows}
    if len(extra) != len(cases) or train.keys() & extra.keys() or dev.keys() & extra.keys():
        raise ValueError("Repeated additional training case")
    train.update(extra)
    # First preserve every matched witness, including wins by the public player.
    seeds = [s for s, case in extra.items() if case["wins"] and case["losses"]]
    if seeds:
        parent = learning_parent(history)
        return {
            "question": "Can new unfiltered training starts improve the leading public policy?",
            "parent": parent["round"],
            "focus": parent["proposal"]["focus"],
            "search": parent["proposal"]["search"],
            "penalty": parent["proposal"]["penalty"],
            "bootstrap": True,
            **inherited(parent["proposal"]),
            "supply": spec,
            "seeds": seeds,
        }
    proposal = propose(train, history, used, batch, character=character)
    if not proposal:
        # A stream may have no Heart entrances, or only victories without
        # contrasting losses. Consume its ordinal and account for its cost.
        parent = leader(history)
        original = parent["proposal"]
        proposal = {
            "question": "Did the next unfiltered training stream supply a usable fight?",
            "evidence": {"starts": spec["n"], "entrances": len(cases)},
            "parent": parent["round"],
            "focus": original["focus"],
            "search": original["search"],
            "penalty": original["penalty"],
            "bootstrap": True,
            "empty_supply": True,
            "seeds": [],
        }
    proposal["supply"] = spec
    return proposal


def load(root, character, workers, device, *, readonly=False):
    if character == "watcher":
        return archive.training(), archive.development()
    specs = {role: panels.plan(character, role) for role in ("train", "dev")}
    history = list(saved(character))
    seen = set()
    for spec in specs.values():
        panels.reserve(seen, panels.seeds(spec))
    panels.check_reserved(seen)
    panels.reserve(seen, (s["seed"] for s in history))
    result = []
    with ProcessPoolExecutor(workers, initializer=battles.setup, initargs=(character,)) as pool:
        for split, operation in (("train", harvest), ("dev", reference)):
            spec = specs[split]
            folder = root / split
            if readonly or (folder / "cohort.json").exists():
                cases, stats = panels.inspect(folder, spec)
                if read(folder / "cohort.json") != stats:
                    raise ValueError("Changed character cohort")
            else:
                cases, _ = panels.collect(folder, spec, device, pool=pool)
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
