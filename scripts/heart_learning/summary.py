"""Human-scale summaries derived only from audited comparisons and training records."""

from .files import read
from .trials import directory


def fraction(count, denominator):
    return count / denominator if denominator else None


def outcomes(report):
    starts, cases = report["starts"], report["entrances"]
    summary = {
        "starts": starts,
        "heart_entrances": cases,
        "entrance_rate": fraction(cases, starts),
        "gained": report["gained"],
        "lost": report["lost"],
        "net": report["net"],
        "paired_p": report["p"],
    }
    for key in ("incumbent", "candidate"):
        arm = report[key]
        summary[key] = {
            "kills": arm["kills"],
            "per_start": arm["per_start"],
            "per_entrance": arm["per_entrance"],
            "turn4": arm["turn4"],
            "turn4_per_entrance": fraction(arm["turn4"], cases),
            "nodes": arm["nodes"],
            "calls": arm["calls"],
            "nodes_per_call": fraction(arm["nodes"], arm["calls"]),
            "inference_seconds": arm["inference_seconds"],
        }
    summary["node_ratio"] = fraction(report["candidate"]["nodes"], report["incumbent"]["nodes"])
    if "cohort" in report:
        cohort = report["cohort"]
        summary["reach_rates"] = {
            level: fraction(n, starts) for level, n in cohort["reached"].items()
        }
        summary["cohort_seconds"] = cohort["seconds"]
        summary["cohort_decisions"] = cohort["calls"]
    if starts:
        summary["delta_pp"] = report["delta_pp"]
        summary["ci95_pp"] = report["ci95_pp"]
    if "wall_seconds" in report:
        summary["wall_seconds"] = report["wall_seconds"]
    return summary


def study(root, through):
    rounds, changes = [], []
    for i in range(through):
        folder = directory(root / "study", i)
        result = read(folder / "result.json")
        rows = read(folder / "teacher.jsonl.gz")
        training_search = [
            stats
            for row in rows
            for stats in (
                (row.get("public") or {}).get("stats"),
                (row.get("single") or {}).get("cost"),
            )
            if stats
        ]
        for row in rows:
            if row.get("single") and row["single"]["win"]:
                label = next(item for item in row["labels"] if item["from"] == "recorded")
                changes.append(
                    {
                        "round": i,
                        "seed": row["seed"],
                        "parent": result["proposal"]["parent"],
                        "turn": label["turn"],
                        "step": label["step"],
                        "prior": label["prior"],
                        "alternative": label["alternative"],
                    }
                )
        rounds.append(
            {
                "round": i,
                "parent": result["proposal"].get("parent"),
                "model": result["model"],
                "question": result["proposal"]["question"],
                "training_fights": len(rows),
                "discoveries": result["discoveries"],
                "single_changes": result["single_changes"],
                "new_pairs": result["new_pairs"],
                "offline_nodes": result["offline_nodes"],
                "training_policy_nodes": sum(s["nodes"] for s in training_search),
                "training_policy_calls": sum(s["calls"] for s in training_search),
                "training_policy_seconds": round(sum(s["seconds"] for s in training_search), 6),
                "search_seconds": result["search_seconds"],
                "fit_seconds": result["fit_seconds"],
                "development_seconds": result["development_seconds"],
                "development": outcomes(result["dev"]),
                "lesson": read(folder / "lesson.json"),
            }
        )
    return {"rounds": rounds, "retrospective_single_changes": changes}


def report(root):
    registry = read(root / "registry.json")
    result = study(root, registry["completed_rounds"])
    result.update(character=registry["character"], active_round=registry["round"], releases=[])
    for i in range(1, registry["cycle"] + 1):
        folder = root / "cycles" / f"{i:03d}"
        frozen = read(folder / "selection.json")
        release = {
            "cycle": i,
            "incumbent": frozen["incumbent"],
            "candidate": frozen["candidate"],
            "decision": read(folder / "decision.json"),
            "development": outcomes(frozen["dev"]),
            "untrained_controls": {},
        }
        retention = folder / "interventions" / "retention.jsonl.gz"
        if retention.exists():
            rows = read(retention)
            release["training_forks"] = {
                key: {
                    "cases": len(rows),
                    "chose_alternative": sum(r["arms"][i]["chose_alternative"] for r in rows),
                    "natural_prefix": sum(r["arms"][i]["reached"] for r in rows),
                    "wins_from_entrance": sum(r["arms"][i]["full"]["stats"]["win"] for r in rows),
                }
                for i, key in enumerate(("untrained", "candidate"))
            }
        for split in ("development", "validation", "final"):
            main = folder / split / "report.json"
            control = folder / "controls" / split / "report.json"
            if main.is_file():
                release[split] = outcomes(read(main))
            if control.is_file():
                release["untrained_controls"][split] = outcomes(read(control))
        result["releases"].append(release)
    return result
