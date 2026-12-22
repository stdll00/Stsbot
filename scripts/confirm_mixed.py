"""Freeze selected city models and repeat matched full runs on independent evaluation panels."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import seed_audit
from scripts.check_mixed import frozen_candidate
from scripts.model_versions import CITY_VALUES, MODELS
from scripts.version_stats import summarize

ARCHIVE = Path("experiments/generalization-v1.7")
PRIMARY = {"ironclad": 57, "students": 34}


def panels(plan):
    """Reuse assignments across characters, never across draws or the release audit."""
    if not plan["masters"] or plan["primary"] != PRIMARY:
        raise ValueError("Missing panels or changed primary outcomes")
    seen = {int(row["seed"]) for row in seed_audit.read_rows(ARCHIVE / "rows.jsonl.gz")}
    jobs = []
    for index, master in enumerate(plan["masters"], 1):
        counts = {h: [1, plan["iron"] if h == "ironclad" else plan["starts"]] for h in MODELS}
        sub = {"format": 1, "masters": [seed_audit.FIXED, master], "counts": counts}
        cases = [
            (f"rep-{index}", hero, i, seed)
            for panel, hero, i, seed in seed_audit.tasks(sub)
            if panel == "fresh"
        ]
        keys = {job[-1] for job in cases}
        if not seen.isdisjoint(keys):
            raise ValueError("Reused evaluation seed")
        seen.update(keys)
        jobs.extend(cases)
    return jobs


def results(plan, jobs, rows):
    groups = seed_audit.grouped_floors(jobs, rows)
    for hero in MODELS:
        groups["all", hero] = [
            pair
            for (block, h), values in groups.items()
            if block != "all" and h == hero
            for pair in values
        ]
    data = []
    for (panel, hero), values in groups.items():
        live = plan["releases"]["models"][hero]["version"]
        versions = (
            [plan["releases"]["previous"][hero]["version"], live]
            if hero == "ironclad"
            else [live, "mixed"]
        )
        data.append({"panel": panel, **summarize(hero, versions, np.asarray(values))})
    return data


def candidates(root, releases):
    return {
        hero: frozen_candidate(root / hero, hero, releases["models"][hero])[0]
        for hero in CITY_VALUES
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the three mixed runs")
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--students", type=int, default=256)
    parser.add_argument("--iron", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "plan.json"
    with TemporaryDirectory() as tmp:
        published = Path(tmp) / "published"
        published.mkdir()
        releases = seed_audit.freeze(published)
        selections = candidates(args.root, releases)
        if args.resume or args.verify:
            plan = json.loads(path.read_text(encoding="utf8"))
            if plan["releases"] != releases:
                releases = seed_audit.freeze(published, archived=True)
            if plan["releases"] != releases or plan["candidates"] != selections:
                raise ValueError("Policy changed since the draw")
        else:
            with path.open("x", encoding="utf8") as stream:
                plan = {
                    "releases": releases,
                    "candidates": selections,
                    "starts": args.students,
                    "iron": args.iron,
                    "masters": [seed_audit.draw_master() for _ in range(args.draws)],
                    "primary": PRIMARY,
                }
                json.dump(plan, stream, ensure_ascii=False, indent=2)
        jobs = panels(plan)
        print("Masters", *plan["masters"], "pairs", len(jobs), flush=True)
        if args.verify:
            output = args.out / "rows.jsonl.gz"
            seed_audit.replay(seed_audit.read_rows(output))
        else:
            alternative = Path(tmp) / "mixed"
            shutil.copytree(published, alternative)
            for hero, choice in selections.items():
                shutil.copyfile(
                    args.root / hero / choice["candidate"], alternative / f"{hero}-city.npz"
                )
            output = seed_audit.run_jobs(args, jobs, published, releases, alternative)
        data = results(plan, jobs, seed_audit.read_rows(output))
        report = seed_audit.report(data)
        print(report)
        if not args.verify:
            (args.out / "report.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    main()
