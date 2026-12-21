"""Check the version labels against the source weights used by the Pages exporter."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path

PREVIOUS = {h: Path("models/a20") / h / "paired.npz" for h in ("silent", "defect", "watcher")}
MODELS = {
    "ironclad": Path("models/a20/grouped.npz"),
    **{h: source.with_name("keyed.npz") for h, source in PREVIOUS.items()},
}


def targets(entry):
    if entry["hero"] == "all":
        return set(MODELS)
    return set(entry["hero"]) if isinstance(entry["hero"], list) else {entry["hero"]}


def check_versions(path=Path("web/versions.json")):
    info = json.loads(path.read_text(encoding="utf8"))
    models, history = info["models"], info["history"]
    if models.keys() != MODELS.keys() or info["previous"].keys() != PREVIOUS.keys():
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
    for hero, source in PREVIOUS.items():
        old = info["previous"][hero]
        if (
            old["family"] != source.stem
            or old["sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or old["version"] == models[hero]["version"]
            or not any(
                row["status"] == "past"
                and hero in targets(row)
                and row["version"] == old["version"]
                and row["date"] == old["date"]
                for row in history
            )
        ):
            raise ValueError(f"Invalid previous browser release for {hero}")
    return info


if __name__ == "__main__":
    for hero, item in check_versions()["models"].items():
        print(hero, item["family"], item["version"], item["sha256"][:12])
