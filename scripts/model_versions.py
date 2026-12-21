"""Check the version labels against the source weights used by the Pages exporter."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path

MODELS = {
    "ironclad": Path("models/a20/grouped.npz"),
    **{h: Path("models/a20") / h / "paired.npz" for h in ("silent", "defect", "watcher")},
}


def targets(entry):
    if entry["hero"] == "all":
        return set(MODELS)
    return set(entry["hero"]) if isinstance(entry["hero"], list) else {entry["hero"]}


def check_versions(path=Path("web/versions.json")):
    info = json.loads(path.read_text(encoding="utf8"))
    models, history = info["models"], info["history"]
    if models.keys() != MODELS.keys():
        raise ValueError("The release list must cover all browser models")
    for hero, source in MODELS.items():
        item = models[hero]
        if (
            item["family"] != source.stem
            or item["sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Update web/versions.json for {hero} before publishing")
        if not item["version"] or not any(
            entry["status"] == "live"
            and hero in targets(entry)
            and entry["version"] == item["version"]
            and entry["date"] == item["date"]
            for entry in history
        ):
            raise ValueError(f"Missing current browser release for {hero}")
    for entry in history:
        date.fromisoformat(entry["date"])
        if not re.fullmatch(r"v\d+(?:\.\d+){1,3}", entry["version"]):
            raise ValueError("Invalid version label")
        if not targets(entry) <= MODELS.keys() or entry["status"] not in {
            "research",
            "live",
            "past",
        }:
            raise ValueError("Unknown model or release status")
        if entry["status"] == "live" and any(
            models[h]["version"] != entry["version"] or models[h]["date"] != entry["date"]
            for h in targets(entry)
        ):
            raise ValueError("Stale browser release")
        if entry.get("metrics") and not entry.get("sample"):
            raise ValueError("Measurements need an evaluation cohort")
    return info


if __name__ == "__main__":
    for hero, item in check_versions()["models"].items():
        print(hero, item["family"], item["version"], item["sha256"][:12])
