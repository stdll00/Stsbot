"""Publish only completed evidence. Resume from it without re-opening old panels."""

import hashlib
import shutil
from pathlib import Path

from .files import digest, read, write

RECORDS = Path("experiments/heart-learning/records")
PANEL_FILES = ("plan.json", "runs.jsonl.gz", "cohort.json", "elapsed.json")


def progress(root):
    """Count completed trials independently of whether a release was decided."""
    registry = root / "registry.json"
    state = (
        read(registry)
        if registry.is_file()
        else {
            "character": read(root / "study/experiment.json")["character"],
            "cycle": 0,
            "round": None,
            "completed_rounds": 0,
        }
    )
    through = 0
    while (root / f"study/rounds/{through:03d}/result.json").is_file():
        through += 1
    if through < max(1, state["completed_rounds"]):
        raise ValueError("Missing development experiments")
    return state, through


def evidence(root):
    """Allow list. Leave worker caches, partial runs and unrelated files behind."""
    registry, through = progress(root)
    if registry["cycle"] or (root / "campaign.json").is_file():
        yield root / "campaign.json"
    yield root / "study" / "experiment.json"
    if registry["character"] != "watcher":
        for split in ("train", "dev"):
            for name in (*PANEL_FILES, "reference.jsonl.gz"):
                yield root / split / name
    for index in range(through):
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
        result = read(folder / "result.json")
        if "actions" in result:
            yield folder / "actions.jsonl.gz"
        if "endings" in result:
            yield folder / "endings.jsonl.gz"
        if "limits" in result:
            yield folder / "limits.jsonl.gz"
        if "resampling" in result:
            for name in ("inputs.json", "time.json", "rollouts.jsonl.gz", "labels.jsonl.gz"):
                yield folder / "resampling" / name
        if "choices" in result:
            yield folder / "choices.jsonl.gz"
        proposal = read(folder / "proposal.json")
        for key, subfolder in (("supply", "supply"), ("extend_dev", "extra-dev")):
            if key in proposal:
                for name in (*PANEL_FILES, "reference.jsonl.gz"):
                    yield folder / subfolder / name
    completed = registry["cycle"]
    pending = (root / f"cycles/{completed + 1:03d}/selection.json").is_file()
    for attempt in range(1, completed + int(pending) + 1):
        folder = root / "cycles" / f"{attempt:03d}"
        yield folder / "selection.json"
        if (folder / "public-check.json").is_file():
            yield folder / "public-check.json"
        decision = None
        if attempt <= completed:
            yield folder / "decision.json"
            decision = read(folder / "decision.json")
        if (folder / "interventions/retention.jsonl.gz").exists():
            yield folder / "interventions/binding.json"
            yield folder / "interventions/retention.jsonl.gz"
        for split in ("development", "validation", "final"):
            if split != "development":
                # Staging a prefix never counts as measuring a panel.
                if decision is None and not (folder / split / "report.json").is_file():
                    continue
                if decision is not None and decision[split] == digest(None):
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
    if completed:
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
    if progress(root)[0]["character"] != character:
        raise ValueError("Wrong character for this record")
    files = manifest(root)
    destination = RECORDS / character
    target = destination / "manifest.json"
    previous = read(target) if target.exists() else {}
    marker = root / "publication.json"
    binding = {"from": digest(previous), "to": digest(files)}
    if previous:
        if not previous.keys() <= files.keys():
            raise ValueError("Cannot drop published evidence")
        if marker.is_file() and read(marker) == binding:
            # A crash may have made new evidence visible before the manifest
            # was replaced. All old artifacts must still be intact. The single
            # mutable file can also match the exact new, audited registry.
            for name, expected in previous.items():
                allowed = {expected, files[name]} if name == "registry.json" else {expected}
                if fingerprint(destination / name) not in allowed:
                    raise ValueError("Published artifacts do not match the manifest")
        else:
            check(destination)
    write(marker, binding)
    transfer(root, destination, files)
    if manifest(destination) != files:
        raise ValueError("Incomplete published record")
    write(target, files)
    marker.unlink()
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
        if local["character"] != character:
            raise ValueError("Wrong local registry")
        if "registry.json" in files and local["cycle"] > read(published / "registry.json")["cycle"]:
            files.pop("registry.json")
    transfer(published, root, files)
