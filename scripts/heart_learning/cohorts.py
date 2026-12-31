"""Extend the Watcher experiment to characters without a large witness catalog."""

import json
from pathlib import Path

from scripts.seed_audit import read_rows
from stsbot.a20.heart_value import PRIOR, Search, ValueModel

from . import archive, battles, panels, routes, teacher, trials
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


def extensions(history):
    return [r["proposal"]["extend_dev"] for r in history if "extend_dev" in r["proposal"]]


def development_cases(root, candidate, dev):
    """Read exactly the development encounters available to a given trial."""
    cases = [r["source"] for r in dev.values()]
    for i in range(candidate + 1):
        trial = trials.directory(root / "study", i)
        proposal = read(trial / "proposal.json")
        if "extend_dev" in proposal:
            path = trial / "extra-dev"
            extra, costs = panels.inspect(path, proposal["extend_dev"])
            if read(path / "cohort.json") != costs:
                raise ValueError("Different development extension")
            cases.extend(extra)
    trial = trials.directory(root / "study", candidate)
    return cases, read(trial / "development.jsonl.gz")


def saturation_group(character, dev, history):
    """Fix a common comparison set without consulting releases or holdouts."""
    if extensions(history) or len(history) < 5:
        return None
    # Every possible incumbent had a positive development gain. Recheck all
    # such models, even below the tied leaders, without reading the registry.
    contenders = {}
    for row in history:
        if row["dev"]["net"] > 0:
            contenders.setdefault(row["model"], row)
    if len(contenders) < 5:
        return None
    ordered = sorted(contenders.values(), key=lambda r: r["dev"]["candidate"]["nodes"])
    if any(r["dev"]["entrances"] != len(dev) for r in ordered):
        return None
    check = {
        "rounds": [r["round"] for r in ordered],
        "position": 0,
        "entrances": len(dev),
        "reference_kills": ordered[0]["dev"]["incumbent"]["kills"],
    }
    if character == "ironclad":
        if len(ordered) != 5 or any(r["dev"]["candidate"]["kills"] != len(dev) for r in ordered):
            return None
    elif character == "defect":
        # A few wins can leave the same small development panel inconclusive
        # even after both one- and two-action training rescues succeeded.
        best = max(r["dev"]["candidate"]["kills"] for r in ordered)
        tied = [r for r in ordered if r["dev"]["candidate"]["kills"] == best]
        if (
            len(dev) > 16
            or len(tied) < 5
            or not any(r.get("single_changes") for r in tied)
            or not any(r.get("double_changes") for r in tied)
        ):
            return None
        check.update(tied=[r["round"] for r in tied], kills=best)
    else:
        return None
    return check


def saturated_trial(dev, history, *, character="ironclad"):
    """Break a tie on one more fixed block and finish that block as a unit."""
    if not history:
        return None
    check = history[-1]["proposal"].get("saturation")
    if check:
        position = check["position"] + 1
        if position == len(check["rounds"]):
            return None
        check = dict(check, position=position)
    else:
        check = saturation_group(character, dev, history)
        if not check:
            return None
    parent = check["rounds"][check["position"]]
    original = history[parent]["proposal"]
    return {
        "question": (
            "Can new development starts distinguish perfect Heart records?"
            if character == "ironclad"
            else "Can more development starts separate Defect policies tied after new rescues?"
        ),
        "saturation": check,
        **({"extend_dev": panels.plan(character, "dev", 2)} if check["position"] == 0 else {}),
        "parent": parent,
        **inherited(original),
        "focus": original["focus"],
        "search": original["search"],
        "penalty": original["penalty"],
        "fixed_state_weights": True,
        "seeds": [],
    }


def development_trial(character, dev, history):
    """Broaden a comparison with little information, without opening a holdout."""
    if character in ("ironclad", "defect"):
        group = saturated_trial(dev, history, character=character)
        if group or character == "ironclad":
            return group
    if character not in ("silent", "defect") or len(dev) >= 8:
        return None
    if any(r["dev"][arm]["kills"] for r in history for arm in ("incumbent", "candidate")):
        return None
    previous = [r for r in history if "extend_dev" in r["proposal"]]
    start = previous[-1]["round"] + 1 if previous else 0
    refills = [r for r in history[start:] if "supply" in r["proposal"]]
    if not refills or len(history) < refills[0]["round"] + 5:
        return None
    recent = history[refills[0]["round"] :]
    discoveries = [r for r in recent if r.get("single_changes") or r.get("double_changes")]
    evidence = {"entrances": len(dev), "comparisons": len(history), "kills": 0}
    if previous:
        # More zeroes alone do not warrant another 65,536 games. Require new
        # winning examples and two fresh training cohorts since the last test.
        if len(refills) < 2:
            return None
        discoveries = discoveries or [r for r in recent if r.get("new_pairs")]
        if not discoveries:
            return None
        evidence.update(
            after_extension=previous[-1]["round"],
            supplies=[r["round"] for r in refills],
            new_examples=[r["round"] for r in discoveries],
        )
    parent = learning_parent(discoveries or history)
    base = parent["proposal"]
    return {
        "question": "Can more unselected development starts distinguish policies with no kills?",
        "evidence": evidence,
        "extend_dev": panels.plan(character, "dev", len(previous) + 2),
        "parent": parent["round"],
        "focus": base["focus"],
        "search": base["search"],
        "penalty": base["penalty"],
        "fixed_state_weights": True,
        "seeds": [],
    }


def broaden(folder, pool, initial, original_dev, dev, history, spec, *, device=None, plans=()):
    """Freeze one extra development cohort and evaluate only its public control."""
    character = spec["character"]
    previous = extensions(history)
    if spec != panels.plan(character, "dev", len(previous) + 2):
        raise ValueError("Different development extension")
    panels.check_splits(
        character,
        initial,
        original_dev,
        plans,
        additions=additions(history),
        extensions=[*previous, spec],
    )
    path = folder / "extra-dev"
    target = path / "reference.jsonl.gz"
    if device is None or target.exists():
        cases, stats = panels.inspect(path, spec)
        if read(path / "cohort.json") != stats:
            raise ValueError("Changed development extension")
        rows = read(target)
    else:
        cases, _ = panels.collect(path, spec, device, pool=pool)
        rows = trials.cached(pool, reference, cases, path / "reference")
        write(target, rows)
    if [row["source"] for row in rows] != cases or any(
        set(row) != {"source", "reference"} for row in rows
    ):
        raise ValueError("Mismatched development extension")
    extra = {row["source"]["seed"]: row for row in rows}
    if len(extra) != len(rows) or dev.keys() & extra.keys():
        raise ValueError("Repeated development entrance")
    return {**dev, **extra}


def replenish(
    folder, pool, initial, train, dev, character, history, used, batch, *, device=None, plans=()
):
    """After exhausting a cohort, collect a fresh training stream, never an evaluation.

    Only call this when no unused, potentially winnable losses remain. Without
    a device, audit an existing stream without generating new games or labels.
    """
    previous = additions(history)
    spec = routes.select(panels.plan(character, "train", len(previous) + 2), folder, history)
    panels.check_splits(
        character, initial, dev, plans, additions=[*previous, spec], extensions=extensions(history)
    )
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
    with battles.executor(workers, character) as pool:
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
