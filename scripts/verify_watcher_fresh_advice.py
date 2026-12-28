"""Check public Watcher suggestions at fixed prefixes and evaluate one-switch rules."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_forks import validate
from scripts.verify_watcher_lines import paired, records
from scripts.watcher_coverage import planner
from scripts.watcher_fresh import PLAN
from scripts.watcher_fresh_advice import METHODS, choose, jobs, nominated
from scripts.watcher_fresh_first import nominations
from scripts.watcher_fresh_remaining import lookup
from scripts.watcher_fresh_single import jobs as losses
from scripts.watcher_fresh_single import join
from stsbot.a20.review import restore

RULES = (*METHODS, "majority", "unanimous")
ORDINALS = (1, 2, 3)


def proposals(reference, votes):
    """List switches in order. Agreement requires exactly the same alternative."""
    if set(votes) != set(METHODS):
        raise ValueError("Different public planners")
    candidates = {rule: [] for rule in RULES}
    for step, (original, *choices) in enumerate(
        zip(reference, *(votes[m] for m in METHODS), strict=True), 1
    ):
        counts = Counter()
        for name, choice in zip(METHODS, choices, strict=True):
            if type(choice) is not int or choice < 0:
                raise ValueError("Invalid action")
            if choice != original:
                candidates[name].append((step, choice))
                counts[choice] += 1
        for choice, count in counts.items():
            if count >= 2:
                candidates["majority"].append((step, choice))
            if count == 3:
                candidates["unanimous"].append((step, choice))
    return candidates


def outcomes(reference, row, prior, branches):
    """Combine saved losses and first-disagreement controls with new control tails."""
    if (prior is not None) != ("extra" in row):
        raise ValueError("Unexpected control branches")
    if prior is not None:
        if branches is not None:
            raise ValueError("Unexpected loss record")
        branches = prior + row["extra"]
    keys = [(r["step"], r["action"]) for r in branches]
    by_choice = dict(zip(keys, branches, strict=True))
    expected = {(i + 1, action) for i, action in nominated(reference, row["proposals"])}
    if len(keys) != len(by_choice) or not expected <= by_choice.keys():
        raise ValueError("Missing or duplicate proposed action")
    if prior is not None and expected != by_choice.keys():
        raise ValueError("Unrequested control")
    if any(type(b["win"]) is not int or b["win"] not in (0, 1) for b in branches):
        raise ValueError("Invalid branch outcome")
    return by_choice


def check(job, row, branches, *, reinfer=False):
    """Replay the original trajectory, never a challenger's private continuation."""
    source, public, prior = job
    entry = study.entrance(source)
    reference = public["continued"]["moves"]
    state = entry.copy()
    beams = {name: planner(name) for name in METHODS}
    # Only decisions with at least one winning option can change the hindsight bound.
    winning = {step for (step, _), b in branches.items() if b["win"]} if prior is None else set()
    for step, action in enumerate(reference, 1):
        obs = {k: v[0] for k, v in state.observation().items()}
        turn = int(obs["scalars"][study.s["turn"]])
        if row["turns"][step - 1] != turn or not obs["mask"][action]:
            raise ValueError("Different reference state")
        for name in METHODS:
            choice = row["proposals"][name][step - 1]
            if not 0 <= choice < len(obs["mask"]) or not obs["mask"][choice]:
                raise ValueError("Illegal proposal")
            if reinfer or step in winning:
                restore(study.game, state.copy())
                if choose(beams[name], obs, turn) != choice:
                    raise ValueError("Different public suggestion")
        if bool(state.step(action)) != (step == len(reference)):
            raise ValueError("Wrong final decision")
    if state.truncated or state.terminal != ("VICTORY" if prior is not None else "DEATH"):
        raise ValueError("Wrong reference outcome")
    if prior is not None:
        for b in row["extra"]:
            validate(entry, reference, b, reinfer)


def compare(reference, switched, won):
    return {
        **paired(reference, won),
        "changed": len(switched),
        "gains": sorted(won - reference, key=int),
        "losses": sorted(reference - won, key=int),
    }


def describe_switches(row, reference, branches):
    """Include winning alternatives that none of the challengers suggested."""
    votes = row["proposals"]
    order = {
        method: {choice: i for i, choice in enumerate(options, 1)}
        for method, options in proposals(reference, votes).items()
    }
    switches = {(i + 1, move) for i, move in nominated(reference, votes)}
    switches.update(key for key, b in branches.items() if b["win"])
    result = []
    for step, action in sorted(switches):
        branch = branches.get((step, action))
        result.append(
            {
                "step": step,
                "turn": row["turns"][step - 1],
                "prior": branch["prior"] if branch else reference[step - 1],
                "action": action,
                "alternative": branch["alternative"] if branch else None,
                "suggested_by": [name for name in METHODS if votes[name][step - 1] == action],
                "occurrence": {
                    method: steps[step, action]
                    for method, steps in order.items()
                    if (step, action) in steps
                },
                "wins": bool(branch and branch["win"]),
            }
        )
    return result


def missed_options(root, eligible):
    """What did the original beam see on wins that no adviser proposed?"""
    single = json.loads((root / "single.json").read_text(encoding="utf8"))
    known = {r["seed"]: r["winners"] for r in single["cases"] if r["winners"]}
    if set(known) != {c["seed"] for c in eligible}:
        raise ValueError("Different one-change wins")
    counts = Counter()
    for case in eligible:
        winners = known[case["seed"]]
        if len(winners) != case["wins"]:
            raise ValueError("Different winning alternatives")
        if case["matched"]:
            continue
        counts["cases"] += 1
        live = [w for w in winners if "live" in w["samples"]]
        if any(w["rank"] <= 2 for w in live):
            counts["live_top_two"] += 1
        elif live:
            counts["live_below_two"] += 1
        elif all(w["samples"] == ["missing"] * 3 for w in winners):
            counts["all_missing"] += 1
        else:
            counts["no_survivor_with_loss_scores"] += 1
    return counts


def summarize(root, rows, *, verify=False, reinfer=False, seed=None):
    panel = lookup(root)
    forced = {s for s, state in panel[2].items() if state == "death"}
    single = records(root / "single.jsonl.gz")
    for job in losses(root, panel):
        join(job, single[job[0]["seed"]])
    first = json.loads((root / "first.json").read_text(encoding="utf8"))
    baseline = set(first["controls"])
    if set(rows) != set(panel[0]) or single.keys() != rows.keys() - forced - baseline:
        raise ValueError("Different advice cohort")

    switched = {(m, k): set() for m in RULES for k in ORDINALS}
    won = {key: set() for key in switched}
    total = Counter()
    coverage = {name: Counter() for name in (*RULES, "any")}
    eligible = []
    for job in jobs(root):
        source, public, prior = job
        key = source["seed"]
        if seed is not None and key != seed:
            continue
        row = rows[key]
        reference = public["continued"]["moves"]
        if key != row["seed"] or len(row["turns"]) != len(reference):
            raise ValueError("Incomplete advice")
        choices = proposals(reference, row["proposals"])
        firsts = {m: next(iter(choices[m]), None) for m in METHODS}
        if firsts != nominations(public):
            raise ValueError("Inconsistent first disagreement")
        if key in forced:
            if "extra" in row:
                raise ValueError("Unexpected forced control")
            by_choice = {}
        else:
            trials = single[key]["branches"] if key in single else None
            by_choice = outcomes(reference, row, prior, trials)
        if verify:
            check(job, row, by_choice, reinfer=reinfer)
        if seed is not None:
            return {
                "seed": key,
                "continued_win": key in baseline,
                "forced": key in forced,
                "switches": describe_switches(row, reference, by_choice),
            }
        total["cases"] += 1
        total["decisions"] += len(reference)
        total["extra_controls"] += len(row.get("extra", []))
        for (method, ordinal), selected in switched.items():
            options = choices[method]
            if len(options) >= ordinal:
                selected.add(key)
                success = key not in forced and by_choice[options[ordinal - 1]]["win"]
            else:
                success = key in baseline
            if success:
                won[method, ordinal].add(key)
        if key not in single:
            continue
        winners = {p for p, b in by_choice.items() if b["win"]}
        total["winning_actions"] += len(winners)
        total["winning_decisions"] += len({s for s, _ in winners})
        if winners:
            total["one_change_wins"] += 1
        choices["any"] = sorted(set().union(*(choices[m] for m in METHODS)))
        for name, options in choices.items():
            hits = winners.intersection(options)
            counts = coverage[name]
            counts["proposals"] += len(options)
            counts["winning_actions"] += len(hits)
            counts["winning_decisions"] += len({s for s, _ in hits})
            if hits:
                counts["rescued"] += 1
                counts[single[key]["group"]] += 1
        if winners:
            hits = sorted(winners.intersection(choices["any"]))
            eligible.append(
                {
                    "seed": key,
                    "group": single[key]["group"],
                    "wins": len(winners),
                    "matched": [
                        {
                            "step": s,
                            "turn": row["turns"][s - 1],
                            "action": a,
                            "methods": [name for name in METHODS if (s, a) in choices[name]],
                        }
                        for s, a in hits
                    ],
                }
            )
    if seed is not None:
        raise ValueError("Unknown seed")
    comparison = {
        name: {str(k): compare(baseline, switched[name, k], won[name, k]) for k in ORDINALS}
        for name in RULES
    }
    if {m: comparison[m]["1"] for m in METHODS} != first["comparison"]:
        raise ValueError("Different first-disagreement results")
    total["first_union"] = len(set().union(*(won[m, 1] for m in METHODS)) - baseline)
    total["hindsight"] = len(baseline) + coverage["any"]["rescued"]
    return {
        "total": total,
        "coverage": coverage,
        "missed": missed_options(root, eligible),
        "comparison": comparison,
        "cases": eligible,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PLAN.parent)
    p.add_argument("--input", type=Path)
    p.add_argument(
        "--reinfer", action="store_true", help="Check all proposals and new control tails"
    )
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path)
    dest.add_argument("--seed")
    args = p.parse_args()
    study.setup()
    rows = records(args.input or args.root / "advice.jsonl.gz")
    report = summarize(args.root, rows, verify=True, reinfer=args.reinfer, seed=args.seed)
    if (
        not args.input
        and not args.seed
        and args.root == PLAN.parent
        and report != json.loads((args.root / "advice.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Different advice report")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report if args.seed else report["total"], indent=2))


if __name__ == "__main__":
    main()
