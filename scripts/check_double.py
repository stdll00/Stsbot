"""Audit the double boss models, the preselected budgets and the unseen A20H panels."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sts_env import EVAL_BIT, eval_seed

from scripts import seed_audit
from scripts.check_endgame import EARLIER
from scripts.check_endgame import ROOT as ENDGAME
from scripts.model_versions import DOUBLE_VALUES, MODELS, check_versions
from scripts.train_double import REPEATS, parents
from scripts.version_stats import paired_interval, summarize

ROOT = Path("experiments/double-boss")
HEROES = ("defect", "watcher")
BUDGETS = (1, 2)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def parent_checks(hero):
    folder = ROOT / hero
    plan, rows = parents(folder)
    fit = read_json(folder / "fit.json")
    if plan["hero"] != hero or fit["hero"] != hero:
        raise ValueError("Wrong character for training set")
    splits = {f: sum(row["fold"] == f for row in rows) for f in ("fit", "dev", "test")}
    if (
        not all(splits.values())
        or splits != fit["parents"]
        or len(rows) * REPEATS[hero] != fit["worlds"]
        or fit["best"] != min(e["score"] for e in fit["history"])
        or hashlib.sha256(DOUBLE_VALUES[hero].read_bytes()).hexdigest() != fit["sha256"]
    ):
        raise ValueError("Training metadata does not match the paired value model")
    return fit


def draw_seeds(masters, n, previous_draws):
    """Verify the complete seed sets against every earlier benchmark."""
    earlier = {
        int(r["seed"])
        for path in (
            EARLIER / "rows.jsonl.gz",
            EARLIER / "repeats/rows.jsonl.gz",
            ENDGAME / "blind.jsonl.gz",
        )
        for r in seed_audit.read_rows(path)
    }
    for master in previous_draws.values():
        earlier.update(eval_seed(master, i) for i in range(1024))
    draws = {}
    for panel, master in masters.items():
        if not 2**61 <= master < 2**62:
            raise ValueError("Invalid evaluation master")
        seeds = [eval_seed(master, i) for i in range(n)]
        if (
            len(set(seeds)) != n
            or any(not s & EVAL_BIT for s in seeds)
            or not earlier.isdisjoint(seeds)
        ):
            raise ValueError("Duplicate or previously used evaluation seed")
        earlier.update(seeds)
        draws[panel] = seeds
    panel_seeds = set().union(*draws.values())
    if any(
        eval_seed(m, i) in panel_seeds
        for m, count in seed_audit.RESERVED.items()
        for i in range(count)
    ):
        raise ValueError("Overlap with the original benchmarks")
    return draws


def assignments(plan, confirmation=None):
    """Pair heroes across fresh draws. Reject every previous panel before computing scores."""
    if (
        plan["baseline"] != "v1.7"
        or plan["primary"] != 55
        or plan["secondary"] != [51, 56, 57]
        or plan["heroes"] != list(HEROES)
        or plan["count"] != 2048
        or plan["controls"] != {"ironclad": 16, "silent": 2048}
        or list(plan["masters"]) != ["draw1", "draw2", "draw3"]
    ):
        raise ValueError("Unexpected evaluation plan")
    n = plan["count"]
    jobs = []
    masters = dict(plan["masters"])
    if confirmation is not None:
        if (
            confirmation["heroes"] != list(HEROES)
            or list(confirmation["masters"]) != ["confirm"]
            or confirmation["count"] != n
            or confirmation["primary"] != 57
            or confirmation["secondary"] != [55, 56]
            or confirmation["versions"] != ["v1.9", "v1.9.1"]
        ):
            raise ValueError("Unexpected confirmation plan")
        masters.update(confirmation["masters"])
    for panel, seeds in draw_seeds(masters, n, plan["previous_draws"]).items():
        for h in HEROES if panel == "confirm" else MODELS:
            jobs.extend((panel, h, i, s) for i, s in enumerate(seeds[: plan["controls"].get(h, n)]))
    return jobs


def selection(dev):
    """Use first-published v1.8 panels for development only, retaining the v1.7 side."""
    references = [
        r for r in seed_audit.read_rows(ENDGAME / "blind.jsonl.gz") if r["floors"][0] >= 50
    ]
    scores = {h: [] for h in HEROES}
    for turns, rows in zip(BUDGETS, dev, strict=True):
        groups = {h: [] for h in HEROES}
        for old, row in zip(references, rows, strict=True):
            if (
                seed_audit.row_key(row) != seed_audit.row_key(old)
                or row["actions"][0] != old["actions"][0]
                or row["floors"][0] != old["floors"][0]
            ):
                raise ValueError("Unexpected development start")
            groups[row["hero"]].append(row["floors"][1])
        for h, values in groups.items():
            scores[h].append(
                {"turns": turns, "counts": [sum(f >= k for f in values) for k in (51, 55, 56, 57)]}
            )
    picks = {}
    for h, options in scores.items():
        pick = max(options, key=lambda v: (v["counts"][1], v["counts"][2], -v["turns"]))
        picks[h] = {"trials": 2, "turns": pick["turns"], "sha256": parent_checks(h)["sha256"]}
    return {"scores": scores, "picks": picks}


def recompute():
    return selection(seed_audit.read_rows(ROOT / f"dev-{turns}.jsonl.gz") for turns in BUDGETS)


def panels():
    return seed_audit.grouped_floors(
        assignments(read_json(ROOT / "draws.json")), seed_audit.read_rows(ROOT / "rows.jsonl.gz")
    )


def charts(groups):
    """Include controls once. No change in policy means there is no second observation."""
    result = []
    for hero in MODELS:
        versions = ["v1.7", "v1.9"] if hero in HEROES else ["v1.7"]
        sample = []
        for (panel, h), pairs in groups.items():
            if h != hero:
                continue
            if len(versions) == 1 and any(a != b for a, b in pairs):
                raise ValueError("Unchanged control has differing outcomes")
            sample.extend(pairs)
        info = summarize(hero, versions, np.asarray(sample)[:, : len(versions)])
        info["stages"] = [s for s in info["stages"] if s["floor"] >= 50]
        for stage in info["stages"]:
            stage["draws"] = [
                (np.asarray(pairs)[:, : len(versions)] >= stage["floor"]).sum(0).tolist()
                for (_, h), pairs in groups.items()
                if h == hero
            ]
            if len(versions) == 2 and sum(stage["rows"][1][1:]) >= 10:
                stage["interval"] = paired_interval(stage["rows"][1], len(sample)).round(2).tolist()
        result.append({"panel": "double", **info})
    return result


def combined():
    """Match the exploratory follow-up to *all* the trial's Act IV starts."""
    originals = (
        row
        for row in seed_audit.read_rows(ROOT / "rows.jsonl.gz")
        if row["hero"] in HEROES and row["floors"][1] >= 55
    )
    rows = list(seed_audit.read_rows(ROOT / "combined.jsonl.gz"))
    for original, pair in zip(originals, rows, strict=True):
        if (
            seed_audit.row_key(original) != seed_audit.row_key(pair)
            or original["floors"][1] != pair["floors"][0]
            or original["hearts"][1] != pair["hearts"][0]
            or (original["actions"][1] or original["actions"][0]) != pair["actions"][0]
        ):
            raise ValueError("Missing or inconsistent Act IV start")
    return rows


def combined_summary(rows, hero):
    values = np.asarray([r["floors"] for r in rows if r["hero"] == hero])
    return {
        "starts": len(values),
        "arrivals": (values >= 56).sum(0).tolist(),
        "lost": int(((values[:, 0] >= 56) & (values[:, 1] < 56)).sum()),
        "wins": (values >= 57).sum(0).tolist(),
    }


def confirmation_summary(manifest):
    """Independent follow-up, fixed after seeing the exploratory combination."""
    plan = read_json(ROOT / "confirm.json")
    if plan["selection"] != {h: manifest["doubleBoss"][h]["config"] for h in HEROES} or plan[
        "final"
    ] != {h: manifest["trial"][h]["final"] for h in HEROES}:
        raise ValueError("Confirmation settings were changed")
    jobs = assignments(read_json(ROOT / "draws.json"), plan)
    rows = list(seed_audit.read_rows(ROOT / "confirm.jsonl.gz"))
    groups = seed_audit.grouped_floors((job for job in jobs if job[0] == "confirm"), rows)
    summary = {}
    for h in HEROES:
        pairs = groups["confirm", h]
        if any(min(a, 55) != min(b, 55) for a, b in pairs):
            raise ValueError("A confirmation run changed before Act IV")
        summary[h] = dict(combined_summary(rows, h), act4=sum(a >= 55 for a, _ in pairs))
    return summary


def validate():
    selection = recompute()
    if selection != read_json(ROOT / "selection.json"):
        raise ValueError("The selected policy was changed after the draw")
    manifest = check_versions()
    if selection["picks"] != {h: spec["config"] for h, spec in manifest["doubleBoss"].items()}:
        raise ValueError("Published settings differ from the selected settings")
    report = charts(panels())
    if manifest["doubleAudit"] != report:
        raise ValueError("Published results differ from the recorded runs")
    extra = combined()
    if any(combined_summary(extra, h) != manifest["combinedTrial"][h]["results"] for h in HEROES):
        raise ValueError("Published follow-up differs from the recorded runs")
    for h, fresh in confirmation_summary(manifest).items():
        if fresh != manifest["combinedTrial"][h]["confirmation"]:
            raise ValueError("Invalid independent confirmation")
    return report


def main():
    for info in validate():
        print(info["hero"], info["count"], [s["rows"] for s in info["stages"]], flush=True)
    for name in ("dev-1", "dev-2", "rows"):
        seed_audit.replay(
            seed_audit.read_rows(ROOT / f"{name}.jsonl.gz"),
            shared_until={h: 50 if h in HEROES else 58 for h in MODELS},
        )
        print("Verified", name, flush=True)
    seed_audit.replay(combined(), shared_until={h: 55 for h in HEROES})
    print("Verified combined", flush=True)
    seed_audit.replay(
        seed_audit.read_rows(ROOT / "confirm.jsonl.gz"), shared_until={h: 55 for h in HEROES}
    )
    print("Verified confirmation", flush=True)


if __name__ == "__main__":
    main()
