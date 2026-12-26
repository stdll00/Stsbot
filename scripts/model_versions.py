"""Check the version labels against the source weights used by the Pages exporter."""

import gzip
import hashlib
import json
import re
from datetime import date
from pathlib import Path

SILENT_VALUE = Path("models/a20/silent/planner/value.npz")
LATE_VALUE = Path("models/a20/silent/planner/late.npz")
ACT3_VALUE = Path("models/a20/silent/planner/act3.npz")
CITY_VALUES = {
    hero: Path("models/a20") / hero / "planner/city.npz" for hero in ("silent", "defect", "watcher")
}
CITY_VALUE = CITY_VALUES["silent"]
DOUBLE_VALUES = {
    hero: Path("models/a20") / hero / "planner/double.npz" for hero in ("defect", "watcher")
}
WATCHER_RETRAINED = Path("models/a20/watcher/planner/double-168.npz")
TRIALS = (
    "trial",
    "doubleBoss",
    "combinedTrial",
    "searchTrial",
    "supplyTrial",
    "deckTrial",
    "bossTrial",
    "powerTrial",
    "stanceTrial",
)
# Alternate student files. Silent editions through v1.16 share city-route weights.
ALTERNATE = {
    "silent": Path("models/a20/silent/city-route.npz"),
    "defect": Path("models/a20/defect/paired.npz"),
    "watcher": Path("models/a20/watcher/paired.npz"),
}
V1_7_MODELS = {
    "ironclad": Path("models/a20/grouped.npz"),
    "silent": ALTERNATE["silent"],
    "defect": Path("models/a20/defect/keyed.npz"),
    "watcher": Path("models/a20/watcher/keyed.npz"),
}
MODELS = {**V1_7_MODELS, "silent": Path("models/a20/silent/engines.npz")}


def v17_model(info, hero):
    return info["previous" if hero == "silent" else "models"][hero]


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


def current_search(hero):
    if hero != "silent":
        return v17_search(hero)
    return {
        "assist": True,
        "sha256": hashlib.sha256(SILENT_VALUE.read_bytes()).hexdigest(),
        "trials": 4,
        "turns": 2,
    }


def v17_search(hero):
    if hero == "ironclad":
        return {"protection": True}
    if hero == "silent":
        config = silent_search(act3=True, city=True)
        config["city"].update(minimum=0.005, threshold=0.9)
        return config
    thresholds = {"defect": 0.5, "watcher": 0.9}
    return {
        "city": {
            "sha256": hashlib.sha256(CITY_VALUES[hero].read_bytes()).hexdigest(),
            "turns": 1,
            "trials": 2,
            "threshold": thresholds[hero],
        }
    }


def trial_release(info, hero):
    spec = info.get("trial", {}).get(hero)
    if not spec:
        return None
    current = v17_model(info, hero)
    return {
        **current,
        "version": spec["version"],
        "search": {**current["search"], "final": spec["final"]},
    }


def double_release(info, hero):
    spec = info.get("doubleBoss", {}).get(hero)
    if not spec:
        return None
    current = v17_model(info, hero)
    return {
        **current,
        "version": spec["version"],
        "search": {**current["search"], "double": spec["config"]},
    }


def combined_release(info, hero):
    spec = info.get("combinedTrial", {}).get(hero)
    if not spec:
        return None
    pair = double_release(info, hero)
    pair["version"] = spec["version"]
    pair["search"]["final"] = info["trial"][hero]["final"]
    return pair


def search_release(info, hero):
    """Apply the new budget to exactly one encounter in the reference release."""
    spec = info.get("searchTrial", {}).get(hero)
    if not spec:
        return None
    if hero == "watcher":
        old = combined_release(info, hero)
        change = {"heart": spec["budget"]}
    else:
        old = v17_model(info, hero)
        change = {"city": {**old["search"]["city"], **spec["budget"]}}
    if old["version"] != spec["from"]:
        raise ValueError("Incompatible search baseline")
    return {**old, "version": spec["version"], "search": {**old["search"], **change}}


def supply_release(info, hero):
    """Keep v1.10 combat through the double boss and in the Heart fight."""
    spec = info.get("supplyTrial", {}).get(hero)
    if spec is None:
        return None
    base = search_release(info, hero)
    if hero != "watcher" or spec["from"] != base["version"]:
        raise ValueError("Invalid Act IV baseline")
    return {**base, "version": spec["version"], "search": {**base["search"], **spec["settings"]}}


def deck_release(info, hero):
    """Retain v1.11 preparation decisions and use v1.10 combat on floor 55."""
    spec = info.get("deckTrial", {}).get(hero)
    if spec is None:
        return None
    old = supply_release(info, hero)
    if hero != "watcher" or spec["from"] != old["version"]:
        raise ValueError("Invalid deck baseline")
    search = {k: v for k, v in old["search"].items() if k != "reserve"}
    return {**old, "version": spec["version"], "search": search}


def boss_release(info, hero):
    """Replace only the value network used for the double boss."""
    spec = info.get("bossTrial", {}).get(hero)
    if spec is None:
        return None
    old = deck_release(info, hero)
    if hero != "watcher" or spec["from"] != old["version"]:
        raise ValueError("Invalid boss baseline")
    double = {**old["search"]["double"], **spec["weights"]}
    return {**old, "version": spec["version"], "search": {**old["search"], "double": double}}


def power_release(info, hero):
    """Attach the deck and combat checks without changing the baseline weights."""
    spec = info.get("powerTrial", {}).get(hero)
    if not spec:
        return None
    if hero not in ("watcher", "silent"):
        raise ValueError("No deck power policy for this character")
    old = boss_release(info, hero) if hero == "watcher" else search_release(info, hero)
    if spec["from"] != old["version"] or spec["version"] != "v1.14":
        raise ValueError("Invalid deck power baseline")
    return {**old, "version": spec["version"], "search": {**old["search"], "deckPower": True}}


def stance_release(info, hero):
    """Prioritize the missing stance cards, retaining v1.14 combat and all weights."""
    spec = info.get("stanceTrial", {}).get(hero)
    if not spec:
        return None
    old = power_release(info, hero)
    if (
        hero != "watcher"
        or spec["from"] != old["version"]
        or spec["version"] != "v1.15"
        or spec["mode"] != "setup"
    ):
        raise ValueError("Invalid stance policy")
    return {
        **old,
        "version": spec["version"],
        "search": {**old["search"], "stancePlan": spec["mode"]},
    }


def heart_path(run):
    """First observed Heart HP per player turn in an A20H recording."""
    turns = {}
    for frame in run["frames"]:
        for enemy in frame.get("enemies", ()) or ():
            if frame["floor"] == 56 and enemy["name"] == "CorruptHeart":
                turns.setdefault(frame["turn"], enemy["hp"])
    return list(turns.values())


def comparison_examples(info, hero):
    return [
        example
        for key in ("models", *TRIALS)
        for example in info.get(key, {}).get(hero, {}).get("examples", [])
    ]


def check_versions(path=Path("web/versions.json")):
    info = json.loads(path.read_text(encoding="utf8"))
    models, history = info["models"], info["history"]
    if models.keys() != MODELS.keys() or info["previous"].keys() != MODELS.keys():
        raise ValueError("The release list must cover all browser models")
    for hero, source in MODELS.items():
        item = models[hero]
        search = current_search(hero)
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
    for hero, source in V1_7_MODELS.items():
        old = info["previous"][hero]
        search = v17_search(hero) if hero == "silent" else None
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
    expected = {
        "v1.6": silent_search(act3=True, city=True),
        "v1.5": silent_search(act3=True),
        "v1.4": silent_search(act3=False),
        "v1.3": None,
    }
    if info.get("archive", {}).keys() != ALTERNATE.keys() or len(archived) != len(expected):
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
    for hero in ("defect", "watcher"):
        entries = info["archive"][hero]
        source = ALTERNATE[hero]
        if len(entries) != 1 or entries[0] != {
            "version": "v1.1",
            "family": source.stem,
            "date": next(
                r["date"] for r in history if r["version"] == "v1.1" and hero in targets(r)
            ),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }:
            raise ValueError(f"Invalid archived browser release for {hero}")
    recording_ids = set()
    victories = info.get("victories", {})
    if (
        victories.keys() != MODELS.keys()
        or info.get("trial", {}).keys() != CITY_VALUES.keys()
        or info.get("doubleBoss", {}).keys() != DOUBLE_VALUES.keys()
        or info.get("combinedTrial", {}).keys() != DOUBLE_VALUES.keys()
        or info.get("searchTrial", {}).keys() != CITY_VALUES.keys()
    ):
        raise ValueError("Incomplete endgame comparison")
    for hero, live in models.items():
        old = info["previous"][hero]
        examples = live.get("examples", [])
        versions = [old["version"]]
        if hero == "silent":
            versions.extend(expected)
        if (
            not examples
            or live["example"] != examples[0]["seed"]
            or [e["from"] for e in examples] != versions
        ):
            raise ValueError(f"Invalid {hero} comparison examples")
        for key in TRIALS:
            if hero not in info.get(key, {}):
                continue
            spec = info[key][hero]
            baseline = v17_model(info, hero)["version"]
            if key == "combinedTrial":
                baseline = info["doubleBoss"][hero]["version"]
            if key in (
                "searchTrial",
                "supplyTrial",
                "deckTrial",
                "bossTrial",
                "powerTrial",
                "stanceTrial",
            ):
                baseline = spec["from"]
            sources = (
                {baseline, info["searchTrial"][hero]["version"]}
                if key == "deckTrial"
                else {baseline}
            )
            if not spec.get("examples") or any(
                example["from"] not in sources
                or example.get("to") != spec["version"]
                or not example.get("label")
                or not example.get("detail")
                for example in spec["examples"]
            ):
                raise ValueError("Invalid trial comparison")
        victory = victories[hero]
        matched = False
        for example in comparison_examples(info, hero):
            seed = example["seed"]
            version = example.get("to", live["version"])
            recording_id = example.get("id", seed)
            if (
                not re.fullmatch(r"[0-9A-NP-Z]{1,13}", seed)
                or recording_id in recording_ids
                or recording_id not in (seed, f"{seed}-{version}")
            ):
                raise ValueError("Invalid comparison seed")
            recording_ids.add(recording_id)
            if example in examples and version != (
                live["version"]
                if example["from"] == old["version"]
                else "v1.7"
                if example["from"] == "v1.6"
                else "v1.6"
            ):
                raise ValueError("Invalid comparison target")
            folder = Path("experiments") / ("browser-" + version)
            data = gzip.decompress((folder / f"match-{seed}.json.gz").read_bytes())
            if hashlib.sha256(data).hexdigest() != example["sha256"]:
                raise ValueError("Invalid recorded comparison digest")
            if victory["seed"] == recording_id:
                _, run = json.loads(data)
                if (
                    not run["win"]
                    or run["hero"] != hero
                    or run["version"] != version
                    or victory
                    != {
                        "seed": seed,
                        "version": version,
                        "hp": run["hp"],
                        "decisions": len(run["frames"]),
                        "heart": heart_path(run),
                    }
                    or not victory["heart"]
                ):
                    raise ValueError("Incorrect Heart victory")
                matched = True
        if not matched:
            raise ValueError("Missing Heart victory")
    for hero, spec in info.get("trial", {}).items():
        if (
            hero not in CITY_VALUES
            or spec.get("version") != "v1.8"
            or spec.get("final")
            != {"first": 56 if hero == "silent" else 55, "trials": 4, "turns": 2}
        ):
            raise ValueError("Unexpected experimental endgame settings")
    for hero, spec in info.get("doubleBoss", {}).items():
        cfg = spec["config"]
        if (
            hero not in DOUBLE_VALUES
            or spec["version"] != "v1.9"
            or info["combinedTrial"][hero]["version"] != "v1.9.1"
            or cfg["trials"] != 2
            or cfg["turns"] not in (1, 2)
            or cfg["sha256"] != hashlib.sha256(DOUBLE_VALUES[hero].read_bytes()).hexdigest()
        ):
            raise ValueError(f"Invalid double boss model for {hero}")
    for hero, spec in info["searchTrial"].items():
        item = search_release(info, hero)
        allowed = {"silent": [(4, 2)], "defect": [(4, 1)], "watcher": [(4, 3), (8, 2)]}
        if item["version"] != "v1.10" or spec["budget"] not in [
            {"trials": trials, "turns": turns} for trials, turns in allowed[hero]
        ]:
            raise ValueError("Invalid search trial settings")
    if info.get("supplyTrial", {}).keys() != {"watcher"}:
        raise ValueError("Missing Act IV comparison")
    release = supply_release(info, "watcher")
    if release["version"] != "v1.11" or info["supplyTrial"]["watcher"]["settings"] != {
        "supplies": {"trials": 6, "turns": 5, "margin": 0.16, "curate": True},
        "reserve": {"hp": 0.034, "potion": 0.1, "risk": 0.0},
    }:
        raise ValueError("Invalid Act IV settings")
    if any(info.get(key, {}).keys() != {"watcher"} for key in ("deckTrial", "bossTrial")):
        raise ValueError("Missing Watcher comparisons")
    deck = deck_release(info, "watcher")
    boss = boss_release(info, "watcher")
    if (
        deck["version"] != "v1.12"
        or boss["version"] != "v1.13"
        or info["bossTrial"]["watcher"]["weights"]
        != {
            "checkpoint": 168,
            "sha256": hashlib.sha256(WATCHER_RETRAINED.read_bytes()).hexdigest(),
        }
    ):
        raise ValueError("Invalid Watcher checkpoint")
    if set(info.get("powerTrial", {})) != {"silent", "watcher"}:
        raise ValueError("Missing deck power comparisons")
    for hero in info["powerTrial"]:
        power_release(info, hero)
    if set(info.get("stanceTrial", {})) != {"watcher"}:
        raise ValueError("Missing Watcher stance trial")
    stance_release(info, "watcher")
    return info


if __name__ == "__main__":
    for hero, item in check_versions()["models"].items():
        print(hero, item["family"], item["version"], item["sha256"][:12])
