"""Publish only completed evidence. Resume from it without re-opening old panels."""

import hashlib
import shutil
from pathlib import Path

from .files import digest, read, write

RECORDS = Path("experiments/heart-learning/records")
PANEL_FILES = ("plan.json", "runs.jsonl.gz", "cohort.json", "elapsed.json")


def evidence(root):
    """Allow list. Leave worker caches, partial runs and unrelated files behind."""
    registry = read(root / "registry.json")
    yield root / "campaign.json"
    yield root / "study" / "experiment.json"
    if registry["character"] != "watcher":
        for split in ("train", "dev"):
            for name in (*PANEL_FILES, "reference.jsonl.gz"):
                yield root / split / name
    for index in range(registry["completed_rounds"]):
        folder = root / "study" / "rounds" / f"{index:03d}"
        for name in (
            "proposal.json",
            "model.json",
            "teacher.jsonl.gz",
            "development.jsonl.gz",
            "lesson.json",
            "result.json",
        ):
            yield folder / name
        if "actions" in read(folder / "result.json"):
            yield folder / "actions.jsonl.gz"
        if "supply" in read(folder / "proposal.json"):
            for name in (*PANEL_FILES, "reference.jsonl.gz"):
                yield folder / "supply" / name
    for attempt in range(1, registry["cycle"] + 1):
        folder = root / "cycles" / f"{attempt:03d}"
        yield folder / "selection.json"
        yield folder / "decision.json"
        if (folder / "interventions/retention.jsonl.gz").exists():
            yield folder / "interventions/binding.json"
            yield folder / "interventions/retention.jsonl.gz"
        decision = read(folder / "decision.json")
        for split in ("development", "validation", "final"):
            if split != "development":
                if decision[split] == digest(None):
                    continue
                cohort = (root if attempt == 1 else folder) / split
                for name in PANEL_FILES:
                    yield cohort / name
                for name in ("binding.json", "pairs.jsonl.gz", "report.json"):
                    yield folder / split / name
            control = folder / "controls" / split
            if (control / "report.json").is_file():
                for name in ("control.json", "predictions.jsonl.gz", "report.json", "time.json"):
                    yield control / name
    yield root / "registry.json"


def fingerprint(path):
    # Git can check out JSON text with different line endings on Windows.
    return (
        hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".gz"
        else digest(read(path))
    )


def manifest(root):
    return {path.relative_to(root).as_posix(): fingerprint(path) for path in evidence(root)}


def transfer(source, destination, files):
    """Never silently overwrite an incompatible local experiment or published round."""
    same = source.resolve() == destination.resolve()
    if same:
        raise ValueError("Select a working directory outside the published record")
    pending = []
    for name, expected in files.items():
        target = destination / name
        if target.exists():
            if fingerprint(target) == expected:
                continue
            if name != "registry.json" or read(target)["cycle"] >= read(source / name)["cycle"]:
                raise ValueError(f"Conflicting experiment history at {target}")
        pending.append(name)
    for name in pending:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.stem + ".partial" + target.suffix)
        shutil.copyfile(source / name, temporary)
        if fingerprint(temporary) != files[name]:
            raise ValueError("Source changed during transfer")
        temporary.replace(target)


def export(root, character):
    if read(root / "registry.json")["character"] != character:
        raise ValueError("Wrong character for this record")
    files = manifest(root)
    destination = RECORDS / character
    transfer(root, destination, files)
    if manifest(destination) != files:
        raise ValueError("Incomplete published record")
    write(destination / "manifest.json", files)
    print("saved", len(files), "verified artifacts in", destination, flush=True)


def check(root):
    files = manifest(root)
    if files != read(root / "manifest.json"):
        raise ValueError("Published artifacts do not match the manifest")
    return files


def restore(root, character):
    """Reuse a published release before allowing another attempt on a fresh checkout."""
    published = RECORDS / character
    if not (published / "manifest.json").is_file():
        return
    files = check(published)
    if (root / "registry.json").exists():
        local = read(root / "registry.json")
        shared = read(published / "registry.json")
        if local["character"] != character:
            raise ValueError("Wrong local registry")
        if local["cycle"] > shared["cycle"]:
            files.pop("registry.json")
    transfer(published, root, files)
