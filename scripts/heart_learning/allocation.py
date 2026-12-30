"""Budget additional development work across independent character studies."""

from copy import copy
from pathlib import Path

from scripts.watcher_fresh import PLAN

from . import controls, ledger, release, streams, summary
from .files import read, write

ORDER = ("watcher", "silent", "defect", "ironclad")


def default_root(character):
    name = "heart-learning" if character == "watcher" else f"heart-learning-{character}"
    return Path("runs") / name


def completed(root):
    path = root / "registry.json"
    return read(path)["cycle"] if path.exists() else 0


def feedback(root, character, cycle):
    """Use only the previous development window. Never read a holdout score."""
    if not cycle or completed(root) < cycle:
        return None

    def through(i):
        return read(root / f"cycles/{i:03d}/selection.json")["through"] if i else 0

    start, stop = through(cycle - 1), through(cycle)
    starts = read(PLAN if character == "watcher" else root / "dev/cohort.json")["n"]
    gains = nodes = calls = 0
    effort = 0.0
    supply_seconds = 0.0
    extra_seconds = 0.0
    for path in root.glob("study/rounds/*/extra-dev/cohort.json"):
        index = int(path.parent.parent.name)
        if index < stop:
            stats = read(path)
            starts += stats["n"]
            if index >= start:
                extra_seconds += stats.get("worker_seconds", stats["seconds"])
                extra_seconds += summary.collected(path.parent)["reference_seconds"]
    for i in range(start, stop):
        folder = root / f"study/rounds/{i:03d}"
        result = read(folder / "result.json")
        # Rechecking an existing model on more starts costs inference time
        # but is not a gain from a new model.
        if "saturation" not in result.get("proposal", {}):
            gains += max(0, result["incremental_kills"])
        effort += result["search_seconds"] + result["fit_seconds"] + result.get("choice_seconds", 0)
        effort += result.get("diagnosis_seconds", 0)
        if "supply" in result.get("proposal", {}):
            supply = summary.refill(folder / "supply")
            supply_seconds += supply.get("worker_seconds", supply["cohort_seconds"])
            supply_seconds += supply["reference_seconds"] + supply["search_seconds"]
        if "reused_from" not in result:
            arm = result["dev"]["candidate"]
            nodes += arm["nodes"]
            calls += arm["calls"]
            # Parallel inference sums are more comparable between worker counts.
            seconds = arm["inference_seconds"]
            if "unchanged_games" in result:
                reused = result["unchanged_games"]
                nodes -= reused["nodes"]
                calls -= reused["calls"]
                if seconds is not None:
                    seconds -= reused["inference_seconds"]
            if "extended_from" in result:
                prior = root / f"study/rounds/{result['extended_from']:03d}/result.json"
                previous = read(prior)["dev"]["candidate"]
                nodes -= previous["nodes"]
                calls -= previous["calls"]
                if seconds is not None and previous["inference_seconds"] is not None:
                    seconds -= previous["inference_seconds"]
                else:
                    seconds = None
            effort += result["development_seconds"] if seconds is None else seconds
    effort += supply_seconds + extra_seconds
    return {
        "rounds": [start, stop],
        "development_starts": starts,
        "additional_kills": gains,
        "candidate_nodes": nodes,
        "candidate_calls": calls,
        "training_refill_seconds": round(supply_seconds, 6),
        **({"development_extension_seconds": round(extra_seconds, 6)} if extra_seconds else {}),
        "seconds": round(effort, 6),
        "gain_per_start_hour": 3600 * gains / starts / max(effort, 1),
    }


def distribute(reports, rounds):
    """Keep one trial each. Allocate the rest by relative gains at bounded weights."""
    if rounds < 1:
        raise ValueError("Positive average development rounds required")
    scores = {ch: (reports[ch] or {}).get("gain_per_start_hour", 0) for ch in ORDER}
    peak = max(scores.values()) or 1
    weights = {ch: 1 + 2 * score / peak for ch, score in scores.items()}
    extra = (rounds - 1) * len(ORDER)
    quotas = {ch: extra * w / sum(weights.values()) for ch, w in weights.items()}
    counts = {ch: 1 + int(quota) for ch, quota in quotas.items()}
    remaining = rounds * len(ORDER) - sum(counts.values())
    order = sorted(ORDER, key=lambda ch: quotas[ch] - int(quotas[ch]), reverse=True)
    for ch in order[:remaining]:
        counts[ch] += 1
    return counts


def run(args, execute):
    """Use the same single-character commands, locks, candidate bindings and gates."""
    requests = {}
    roots = {}
    for character in ORDER:
        child = copy(args)
        child.character = character
        child.root = args.root / character if args.root else None
        roots[character] = child.root or default_root(character)
        requests[character] = child
    if args.action != "run":
        if args.action == "verify":
            if not args.root:
                for character, root in roots.items():
                    if not (root / "study").exists():
                        roots[character] = ledger.RECORDS / character
            streams.check(roots, args.cycles)
        for child in requests.values():
            execute(child)
        return

    destination = args.root or default_root("all")
    if destination.resolve().is_relative_to(ledger.RECORDS.resolve()):
        raise ValueError("Select a working directory outside the published record")
    inactive = set()
    with release.single_writer(destination):
        for character, root in roots.items():
            with release.single_writer(root):
                ledger.restore(root, character)
        for cycle in range(1, args.cycles + 1):
            if getattr(args, "with_controls", False):
                # An interrupted comparison can outlive its already recorded
                # decision. Revisit it even when no release work remains.
                for ch in ORDER:
                    if completed(roots[ch]) >= cycle and controls.pending(roots[ch], cycle):
                        child = copy(requests[ch])
                        child.action, child.cycles = "control", cycle
                        execute(child)
            pending = [ch for ch in ORDER if ch not in inactive and completed(roots[ch]) < cycle]
            if not pending:
                continue
            streams.check(roots, cycle)
            path = destination / "allocations" / f"{cycle:03d}.json"
            if not path.exists():
                evidence = {ch: feedback(roots[ch], ch, cycle - 1) for ch in ORDER}
                counts = distribute(evidence, args.rounds)
                write(path, {"cycle": cycle, "rounds": counts, "previous_development": evidence})
            plan = read(path)
            if plan["cycle"] != cycle or set(plan["rounds"]) != set(ORDER):
                raise ValueError("Inconsistent character allocation")
            print("development budget", cycle, plan["rounds"], flush=True)
            for ch in pending:
                child = requests[ch]
                child.rounds = plan["rounds"][ch]
                child.cycles = cycle
                execute(child)
                if completed(roots[ch]) < cycle:
                    # A frozen selection or no further distinct policy in this study.
                    inactive.add(ch)
            if args.freeze:
                return
