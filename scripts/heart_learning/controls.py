"""Separate the contribution of learning from changes to the public search budget."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from stsbot.a20.heart_value import PRIOR, ValueModel

from . import battles, panels, release, trials
from .files import Elapsed, digest, read, write
from .metrics import summarize


def untrained(record):
    # Same width, shuffles, lookahead, diversity and score blending. Restore the
    # untrained state weights and set every learned action preference to zero.
    model = ValueModel.load(record)
    middle = ValueModel.load(untrained(record["middle"])) if model.middle else None
    return replace(
        model,
        weights=PRIOR,
        actions={} if model.search.advice else None,
        middle=middle,
        partial=PRIOR if model.partial is not None else None,
        turn_weights=0 * model.turn_weights if model.turn_weights is not None else None,
    ).export()


def development_prefix(folder, policy, cases, cycle):
    """Only earlier development predictions for the exact same policy can be reused."""
    if folder.name != "development" or not 0 < cycle < int(folder.parents[1].name):
        raise ValueError("Expected an earlier development control")
    previous = folder.parents[2] / f"{cycle:03d}/controls/development"
    if not (previous / "report.json").exists():
        return []
    binding = read(previous / "control.json")
    if binding["model"] != policy:
        return []
    rows = read(previous / "predictions.jsonl.gz")
    sources = cases[: len(rows)]
    if binding["sources"] != digest(sources) or len(rows) != len(sources):
        raise ValueError("Different development sources for the untrained control")
    if any(
        (r["seed"], r["index"]) != (s["seed"], s["index"]) or len(r["arms"]) != 1
        for r, s in zip(rows, sources, strict=True)
    ):
        raise ValueError("Different development predictions")
    return rows


def sample(folder, policy, cases, workers, *, previous=0):
    trials.commit(folder / "control.json", {"model": policy, "sources": digest(cases)})
    path = folder / "predictions.jsonl.gz"
    if not path.exists():
        rows = []
        reuse = {}
        for cycle in range(previous, 0, -1):
            rows = development_prefix(folder, policy, cases, cycle)
            if rows:
                reuse = {"reused": {"cycle": cycle, "entrances": len(rows)}}
                break
        jobs = [(source, [policy]) for source in cases[len(rows) :]]
        timer = Elapsed(folder / "comparison-time.json")
        with ProcessPoolExecutor(
            workers, initializer=battles.setup, initargs=(policy["character"],)
        ) as pool:
            rows.extend(trials.cached(pool, battles.compare, jobs, folder / "public", timer=timer))
        write(folder / "time.json", {"seconds": timer.checkpoint(done=True), **reuse})
        write(path, rows)
    return read(path)


def match(controls, paired):
    rows = []
    for left, right in zip(controls, paired, strict=True):
        if (
            (left["seed"], left["index"]) != (right["seed"], right["index"])
            or len(left["arms"]) != 1
            or len(right["arms"]) != 2
        ):
            raise ValueError("Mismatched untrained comparison")
        rows.append(dict(right, arms=[left["arms"][0], right["arms"][1]]))
    return rows


def sources(root, folder, frozen, split, dev):
    if split == "development":
        cases = [r["source"] for r in dev.values()]
        for i in range(frozen["candidate"] + 1):
            trial = trials.directory(root / "study", i)
            proposal = read(trial / "proposal.json")
            if "extend_dev" in proposal:
                path = trial / "extra-dev"
                extra, costs = panels.inspect(path, proposal["extend_dev"])
                if read(path / "cohort.json") != costs:
                    raise ValueError("Different development extension for control")
                cases.extend(extra)
        path = trials.directory(root / "study", frozen["candidate"]) / "development.jsonl.gz"
        return cases, read(path), None
    if split not in ("validation", "final"):
        raise ValueError("Unexpected control split")
    report = read(folder / split / "report.json")
    cohort = (root if frozen["attempt"] == 1 else folder) / split
    cases, costs = panels.inspect(cohort, frozen["plans"][split])
    if report["cohort"] != costs:
        raise ValueError("Different control cohort")
    return cases, read(folder / split / "pairs.jsonl.gz"), report["starts"]


def check(folder, frozen, cases, pairs, starts):
    policy = untrained(frozen["models"][1])
    if read(folder / "control.json") != {"model": policy, "sources": digest(cases)}:
        raise ValueError("Different untrained model")
    predictions = read(folder / "predictions.jsonl.gz")
    rows = match(predictions, pairs)
    report = summarize(rows, starts=starts)
    timing = read(folder / "time.json")
    if "reused" in timing:
        reuse = timing["reused"]
        prefix = development_prefix(folder, policy, cases, reuse["cycle"])
        if not prefix or len(prefix) != reuse["entrances"] or prefix != predictions[: len(prefix)]:
            raise ValueError("Changed untrained development prefix")
        report["reused"] = reuse
    report.update(
        selection=digest(frozen),
        pairs=digest(rows),
        wall_seconds=timing["seconds"],
    )
    return rows, report


def pending(root, attempt):
    """Only decided cycles and only the splits already measured in that decision."""
    folder = root / "cycles" / f"{attempt:03d}"
    if not (folder / "decision.json").is_file():
        return False
    if not (folder / "interventions/retention.jsonl.gz").is_file():
        return True
    return any(
        not (folder / "controls" / split / "report.json").is_file()
        for split in ("development", "validation", "final")
        if split == "development" or (folder / split / "report.json").is_file()
    )


def evaluate(root, character, dev, attempt, workers):
    """Strictly secondary. Never select, tune or promote from these comparisons."""
    folder = root / "cycles" / f"{attempt:03d}"
    release.approved(root, character, attempt)
    frozen = read(folder / "selection.json")
    policy = untrained(frozen["models"][1])
    for split in ("development", "validation", "final"):
        if split != "development" and not (folder / split / "report.json").exists():
            continue
        dest = folder / "controls" / split
        cases, paired, starts = sources(root, folder, frozen, split, dev)
        sample(dest, policy, cases, workers, previous=attempt - 1 if split == "development" else 0)
        rows, report = check(dest, frozen, cases, paired, starts)
        release.replay_pairs(battles.Battles(character), cases, rows)
        trials.commit(dest / "report.json", report)
        print("learning effect", split, report, flush=True)
