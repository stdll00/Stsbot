"""Check the version labels against the source weights used by the Pages exporter."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path

LATE_VALUE = Path("models/a20/silent/planner/late.npz")
ACT3_VALUE = Path("models/a20/silent/planner/act3.npz")
PREVIOUS = {
    "silent": Path("models/a20/silent/city-route.npz"),
    "defect": Path("models/a20/defect/paired.npz"),
    "watcher": Path("models/a20/watcher/paired.npz"),
}
MODELS = {
    "ironclad": Path("models/a20/grouped.npz"),
    "silent": Path("models/a20/silent/city-route.npz"),
    "defect": Path("models/a20/defect/keyed.npz"),
    "watcher": Path("models/a20/watcher/keyed.npz"),
}


def targets(entry):
    if entry["hero"] == "all":
        return set(MODELS)
    return set(entry["hero"]) if isinstance(entry["hero"], list) else {entry["hero"]}


def current_targets(entry):
    return targets(entry) - set(entry.get("retired", [])) if entry["status"] == "live" else set()


def silent_search(*, act3):
    config = {
        "sha256": hashlib.sha256(LATE_VALUE.read_bytes()).hexdigest(),
        "trials": 2,
        "turns": 1,
        "threshold": 0.2,
    }
    if act3:
        config["act3"] = {
            "sha256": hashlib.sha256(ACT3_VALUE.read_bytes()).hexdigest(),
            "trials": 2,
            "turns": 2,
            "threshold": 0.75,
        }
    return config


def check_versions(path=Path("web/versions.json")):
    info = json.loads(path.read_text(encoding="utf8"))
    models, history = info["models"], info["history"]
    if models.keys() != MODELS.keys() or info["previous"].keys() != PREVIOUS.keys():
        raise ValueError("The release list must cover all browser models")
    for hero, source in MODELS.items():
        item = models[hero]
        search = silent_search(act3=True) if hero == "silent" else None
        if (
            item["family"] != source.stem
            or item["sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or item.get("search") != search
        ):
            raise ValueError(f"Update web/versions.json for {hero} before publishing")
        if not item["version"] or not any(
            hero in current_targets(entry)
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
        if "retired" in entry and (
            entry["status"] != "live" or not set(entry["retired"]) < targets(entry)
        ):
            raise ValueError("Invalid partial release")
        if any(
            models[h]["version"] != entry["version"] or models[h]["date"] != entry["date"]
            for h in current_targets(entry)
        ):
            raise ValueError("Stale browser release")
        if entry.get("metrics") and not entry.get("sample"):
            raise ValueError("Measurements need an evaluation cohort")
    for hero, source in PREVIOUS.items():
        old = info["previous"][hero]
        search = silent_search(act3=False) if hero == "silent" else None
        if (
            old["family"] != source.stem
            or old.get("search") != search
            or old["sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or old["version"] == models[hero]["version"]
            or not any(
                (row["status"] == "past" or hero in row.get("retired", []))
                and hero in targets(row)
                and row["version"] == old["version"]
                and row["date"] == old["date"]
                for row in history
            )
        ):
            raise ValueError(f"Invalid previous browser release for {hero}")
    # The older comparison reuses the previous Silent file without either planner.
    archived = info.get("archive", {}).get("silent", {})
    old = info["previous"]["silent"]
    if (
        set(info.get("archive", {})) != {"silent"}
        or archived.get("family") != old["family"]
        or archived.get("sha256") != old["sha256"]
        or "search" in archived
        or archived.get("version") == old["version"]
        or not any(
            entry["status"] == "past"
            and "silent" in targets(entry)
            and entry["version"] == archived.get("version")
            and entry["date"] == archived.get("date")
            for entry in history
        )
    ):
        raise ValueError("Invalid archived browser release for silent")
    return info


if __name__ == "__main__":
    for hero, item in check_versions()["models"].items():
        print(hero, item["family"], item["version"], item["sha256"][:12])
