"""Check the version labels against the source weights used by the Pages exporter."""

import gzip
import hashlib
import json
import re
from datetime import date
from pathlib import Path

LATE_VALUE = Path("models/a20/silent/planner/late.npz")
ACT3_VALUE = Path("models/a20/silent/planner/act3.npz")
CITY_VALUE = Path("models/a20/silent/planner/city.npz")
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


def silent_search(*, act3, city=False):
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
    if city:
        config["city"] = {
            "sha256": hashlib.sha256(CITY_VALUE.read_bytes()).hexdigest(),
            "trials": 2,
            "turns": 2,
            "threshold": 0.5,
        }
    return config


def check_versions(path=Path("web/versions.json")):
    info = json.loads(path.read_text(encoding="utf8"))
    models, history = info["models"], info["history"]
    if models.keys() != MODELS.keys() or info["previous"].keys() != PREVIOUS.keys():
        raise ValueError("The release list must cover all browser models")
    for hero, source in MODELS.items():
        item = models[hero]
        search = silent_search(act3=True, city=True) if hero == "silent" else None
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
        search = silent_search(act3=True) if hero == "silent" else None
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
    # All archived Silent versions share one policy file. Only the search budgets differ.
    archived = info.get("archive", {}).get("silent", [])
    old = info["previous"]["silent"]
    expected = {"v1.4": silent_search(act3=False), "v1.3": None}
    if set(info.get("archive", {})) != {"silent"} or len(archived) != len(expected):
        raise ValueError("Invalid archived browser release for silent")
    for item, (version, search) in zip(archived, expected.items(), strict=True):
        if (
            item["family"] != old["family"]
            or item["sha256"] != old["sha256"]
            or item.get("search") != search
            or item["version"] != version
            or version in (old["version"], models["silent"]["version"])
            or not any(
                entry["status"] == "past"
                and "silent" in targets(entry)
                and entry["version"] == version
                and entry["date"] == item["date"]
                for entry in history
            )
        ):
            raise ValueError("Invalid archived browser release for silent")
    live = models["silent"]
    examples = live.get("examples", [])
    if (
        not examples
        or live["example"] != examples[0]["seed"]
        or [e["from"] for e in examples] != [old["version"], *expected]
    ):
        raise ValueError("Invalid silent comparison examples")
    for example in examples:
        if not re.fullmatch(r"[0-9A-NP-Z]{1,13}", example["seed"]):
            raise ValueError("Invalid comparison seed")
        folder = Path("experiments") / ("browser-" + live["version"])
        data = gzip.decompress((folder / f"match-{example['seed']}.json.gz").read_bytes())
        if hashlib.sha256(data).hexdigest() != example["sha256"]:
            raise ValueError("Invalid recorded comparison digest")
    return info


if __name__ == "__main__":
    for hero, item in check_versions()["models"].items():
        print(hero, item["family"], item["version"], item["sha256"][:12])
