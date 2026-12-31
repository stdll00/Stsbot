"""Human-scale summaries derived only from audited comparisons and training records."""

from collections import Counter

from scripts.watcher_fresh import PLAN

from . import controls
from .files import read
from .ledger import progress
from .metrics import summarize
from .trials import directory


def fraction(count, denominator):
    return count / denominator if denominator else None


def outcomes(report, *, development_starts=None):
    starts, cases = report["starts"] or development_starts, report["entrances"]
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
            "per_start": fraction(arm["kills"], starts),
            "per_entrance": arm["per_entrance"],
            "turn4": arm["turn4"],
            "turn4_per_entrance": fraction(arm["turn4"], cases),
            "nodes": arm["nodes"],
            "calls": arm["calls"],
            **({"overflow_calls": arm["overflow_calls"]} if arm.get("overflow_calls") else {}),
            **{
                k: arm[k]
                for k in ("assist_calls", "failure_checks", "wide_calls", "reserved", "preserved")
                if k in arm
            },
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
        if "worker_seconds" in cohort:
            summary["cohort_worker_seconds"] = cohort["worker_seconds"]
        summary["cohort_decisions"] = cohort["calls"]
    if report["starts"]:
        summary["delta_pp"] = report["delta_pp"]
        summary["ci95_pp"] = report["ci95_pp"]
    if "wall_seconds" in report:
        summary["wall_seconds"] = report["wall_seconds"]
    if "reused" in report:
        summary["reused"] = report["reused"]
    return summary


def final_overlap(pairs, predictions, starts):
    """Account for every final start once, after the optional control has completed."""
    matched = controls.match(predictions, pairs)
    names = ("incumbent", "untrained", "candidate")
    counts = Counter()
    direct = []
    for row, other in zip(pairs, matched, strict=True):
        left, right = row["arms"]
        middle = other["arms"][0]
        arms = (left, middle, right)
        winners = [name for name, arm in zip(names, arms, strict=True) if arm["stats"]["win"]]
        counts["+".join(winners) or "none"] += 1
        direct.append(dict(row, arms=[left, middle]))
    comparison = summarize(direct, starts=starts)
    return {
        "not_reached": starts - len(pairs),
        "winners_at_heart": dict(counts),
        "untrained_vs_incumbent": {
            key: comparison[key] for key in ("gained", "lost", "net", "p", "delta_pp", "ci95_pp")
        },
    }


def collected(folder):
    """Keep historical battles and newly generated starts out of each other's denominators."""
    cohort = read(folder / "cohort.json")
    rows = read(folder / "reference.jsonl.gz")
    fresh = cohort["reached"]["56"]
    stats = [row["reference"]["stats"] for row in rows]
    searches = [row["search"] for row in rows if "search" in row]
    substitutions = []
    for row in searches:
        if row.get("single") and row["single"]["win"]:
            fork = next(x for x in row["labels"] if x["from"] == "recorded")
            substitutions.append(
                {
                    "seed": row["seed"],
                    **{k: fork[k] for k in ("turn", "step", "prior", "alternative")},
                }
            )
    return {
        "historical_entrances": len(rows) - fresh,
        "new_starts": cohort["n"],
        "new_entrances": fresh,
        "new_entrance_rate": fraction(fresh, cohort["n"]),
        "reference_calls": sum(s["calls"] for s in stats),
        "reference_seconds": round(sum(s["seconds"] for s in stats), 6),
        "reference_overflow_calls": sum(s.get("overflow_calls", 0) for s in stats),
        "counterfactuals": len(searches),
        "discoveries": sum("recorded" in row["wins"] for row in searches),
        "offline_nodes": sum(a["nodes"] for row in searches for a in row["attempts"]),
        "search_seconds": round(sum(r["seconds"] for r in searches), 6),
        "retrospective_single_changes": substitutions,
    }


def refill(folder):
    cost = read(folder / "cohort.json")
    return {
        **collected(folder),
        "cohort_seconds": cost["seconds"],
        "cohort_decisions": cost["calls"],
        **({"worker_seconds": cost["worker_seconds"]} if "worker_seconds" in cost else {}),
        **{
            key: cost[key]
            for key in (
                "training_route",
                "forecasts",
                "forecast_samples",
                "simulated_steps",
                "reviews",
                "changed_actions",
            )
            if key in cost
        },
    }


def study(root, through, development_starts=None):
    rounds, changes, doubles = [], [], []
    for i in range(through):
        folder = directory(root / "study", i)
        result = read(folder / "result.json")
        rows = read(folder / "teacher.jsonl.gz")
        extension = {}
        if "extend_dev" in result["proposal"]:
            panel = read(folder / "extra-dev/cohort.json")
            development_starts += panel["n"]
            extension = {"development_extension": panel}
        training_search = [
            stats
            for row in rows
            if "substitution_limit" not in row
            for stats in (
                (row.get("public") or {}).get("stats"),
                row.get("expert"),
                (row.get("single") or {}).get("cost"),
            )
            if stats
        ]
        training_search.extend(
            attempt["cost"]
            for row in rows
            if "substitution_limit" in row
            for attempt in row["attempts"]
        )
        training_search.extend(
            cost for row in rows for cost in row.get("continuations", {}).values()
        )
        for row in rows:
            if row.get("double"):
                doubles.append(
                    {
                        "round": i,
                        "seed": row["seed"],
                        "changes": [
                            {k: label[k] for k in ("turn", "step", "prior", "alternative")}
                            for label in row["labels"]
                        ],
                    }
                )
            if row.get("single") and row["single"]["win"]:
                label = next(item for item in row["labels"] if item["from"] == "recorded")
                changes.append(
                    {
                        "round": i,
                        "seed": row["seed"],
                        "parent": result["proposal"]["parent"] if row.get("public") else None,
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
                **({"reused_from": result["reused_from"]} if "reused_from" in result else {}),
                **({"extended_from": result["extended_from"]} if "extended_from" in result else {}),
                **(
                    {"unchanged_games": result["unchanged_games"]}
                    if "unchanged_games" in result
                    else {}
                ),
                **extension,
                "question": result["proposal"]["question"],
                **({"supply": refill(folder / "supply")} if "supply" in result["proposal"] else {}),
                "training_fights": len(rows),
                "discoveries": result["discoveries"],
                **({"silent_expert": result["silent_expert"]} if "silent_expert" in result else {}),
                "single_changes": result["single_changes"],
                **(
                    {"public_comparison": result["public_comparison"]}
                    if "public_comparison" in result
                    else {}
                ),
                **({"rechecked": result["rechecked"]} if "rechecked" in result else {}),
                **({"substitutions": result["substitutions"]} if "substitutions" in result else {}),
                **(
                    {"substitution_seconds": round(sum(row["seconds"] for row in rows), 6)}
                    if "substitutions" in result
                    else {}
                ),
                **(
                    {"double_changes": result["double_changes"]}
                    if "double_changes" in result
                    else {}
                ),
                "new_pairs": result["new_pairs"],
                **({"ending_pairs": result["ending_pairs"]} if "ending_pairs" in result else {}),
                **(
                    {
                        "training_choices": result["choice_stats"],
                        "choice_seconds": result["choice_seconds"],
                    }
                    if "choices" in result
                    else {}
                ),
                "offline_nodes": result["offline_nodes"],
                "training_policy_nodes": sum(s["nodes"] for s in training_search),
                "training_policy_calls": sum(s["calls"] for s in training_search),
                "training_policy_seconds": round(sum(s["seconds"] for s in training_search), 6),
                "search_seconds": result["search_seconds"],
                **(
                    {"diagnosis_seconds": result["diagnosis_seconds"]}
                    if "diagnosis_seconds" in result
                    else {}
                ),
                **(
                    {"within_turn_pairs": result["training"]["partial"]["pairs"]}
                    if "partial" in result["training"]
                    else {}
                ),
                "fit_seconds": result["fit_seconds"],
                **{
                    name: result["training"][name]
                    for name in ("regularization", "turn_comparison", "limit_comparison")
                    if name in result["training"]
                },
                **({"resampling": result["resampling"]} if "resampling" in result else {}),
                "development_seconds": result["development_seconds"],
                "development": outcomes(result["dev"], development_starts=development_starts),
                "lesson": read(folder / "lesson.json"),
            }
        )
    return {
        "rounds": rounds,
        "retrospective_single_changes": changes,
        **({"retrospective_double_changes": doubles} if doubles else {}),
    }


def report(root):
    registry, through = progress(root)
    starts = (
        read(PLAN)["n"]
        if registry["character"] == "watcher"
        else read(root / "dev/cohort.json")["n"]
    )
    result = study(root, through, starts)
    result.update(
        character=registry["character"],
        active_round=registry["round"],
        awaiting_decision=list(range(registry["completed_rounds"], through)),
        releases=[],
    )
    if registry["character"] != "watcher":
        result["training_collection"] = collected(root / "train")
        result["cohorts"] = {role: read(root / role / "cohort.json") for role in ("train", "dev")}
        supplements = [
            trial["development_extension"]
            for trial in result["rounds"]
            if "development_extension" in trial
        ]
        if supplements:
            parts = [result["cohorts"]["dev"], *supplements]
            total = sum(part["n"] for part in parts)
            reached = {
                level: sum(part["reached"][level] for part in parts)
                for level in parts[0]["reached"]
            }
            result["combined_development"] = {
                "starts": total,
                "reached": reached,
                "reach_rates": {level: n / total for level, n in reached.items()},
                "calls": sum(part["calls"] for part in parts),
                "seconds": round(sum(part["seconds"] for part in parts), 6),
            }
    completed = registry["cycle"]
    pending = (root / f"cycles/{completed + 1:03d}/selection.json").is_file()
    for i in range(1, completed + int(pending) + 1):
        folder = root / "cycles" / f"{i:03d}"
        frozen = read(folder / "selection.json")
        starts = result["rounds"][frozen["candidate"]]["development"]["starts"]
        release = {
            "cycle": i,
            "incumbent": frozen["incumbent"],
            "candidate": frozen["candidate"],
            "decision": read(folder / "decision.json") if i <= completed else None,
            "development": outcomes(frozen["dev"], development_starts=starts),
            "untrained_controls": {},
        }
        if (folder / "public-check.json").is_file():
            check = read(folder / "public-check.json")
            release["public_check"] = {
                "positions": len(check["positions"]),
                "seconds": check["seconds"],
                **{
                    key: sum(r[key] for r in check["positions"])
                    for key in ("calls", "nodes", "fallbacks")
                },
            }
        retention = folder / "interventions" / "retention.jsonl.gz"
        if retention.exists():
            experiments = read(retention)
            rows = [r for r in experiments if "second" not in r["fork"]]
            release["training_forks"] = {
                key: {
                    "cases": len(rows),
                    "chose_alternative": sum(r["arms"][i]["chose_alternative"] for r in rows),
                    "natural_prefix": sum(r["arms"][i]["reached"] for r in rows),
                    "wins_from_entrance": sum(r["arms"][i]["full"]["stats"]["win"] for r in rows),
                }
                for i, key in enumerate(("untrained", "candidate"))
            }
            linked = [r for r in experiments if "second" in r["fork"]]
            if linked:
                release["training_sequences"] = {}
                for j, name in enumerate(("untrained", "candidate")):
                    arms = [r["arms"][j] for r in linked]
                    release["training_sequences"][name] = {
                        "cases": len(arms),
                        "first_after_prefix": sum(a["chose_alternative"] for a in arms),
                        "second_after_prefix": sum(a["second"]["chose_alternative"] for a in arms),
                        "both_from_entrance": sum(
                            a["second"]["reached"] and a["second"]["chose_alternative"]
                            for a in arms
                        ),
                        "wins_from_entrance": sum(a["full"]["stats"]["win"] for a in arms),
                    }
        for split in ("development", "validation", "final"):
            main = folder / split / "report.json"
            control = folder / "controls" / split / "report.json"
            if main.is_file():
                release[split] = outcomes(read(main))
            if control.is_file():
                release["untrained_controls"][split] = outcomes(
                    read(control), development_starts=starts if split == "development" else None
                )
        if release["decision"] and "final" in release["untrained_controls"]:
            release["final_overlap"] = final_overlap(
                read(folder / "final/pairs.jsonl.gz"),
                read(folder / "controls/final/predictions.jsonl.gz"),
                frozen["plans"]["final"]["n"],
            )
        result["releases"].append(release)
    return result
