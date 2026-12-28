"""Check each counterfactual tail and identify the last correction on the winning replay."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import DATA, records, replay
from scripts.watcher_handoff import STAGES, jobs
from stsbot.a20.review import describe


def verify_case(job, row, *, recompute=False, show=False):
    panel, source, name, guide, played = job
    if (row["seed"], row["panel"], row["guide"]) != (source["seed"], panel, name):
        raise ValueError("Incorrect witness or source")
    stages = row["attempts"]
    if not stages:
        raise ValueError("No handoff")
    entry = study.entrance(source)
    if replay(study.game, entry, played, "original")[0]:
        raise ValueError("Expected an original loss")
    if not replay(study.game, entry, guide, "guide")[0]:
        raise ValueError("Expected a winning guide")
    state = entry.copy()
    pos = 0
    previous = played
    for i, trial in enumerate(stages):
        step = trial["step"] - 1
        if not pos <= step < min(len(guide), len(previous)):
            raise ValueError("Invalid correction step")
        if guide[:step] != previous[:step] or guide[step] == previous[step]:
            raise ValueError("Not the first disagreement")
        for action in guide[pos:step]:
            if state.step(action):
                raise ValueError("Correction after terminal step")
        obs = {k: v[0] for k, v in state.observation().items()}
        if trial["turn"] != obs["scalars"][study.s["turn"]]:
            raise ValueError("Wrong turn")
        if show:
            print(
                f"#{i + 1}  T{trial['turn']}  step {step + 1}  "
                f"{describe(obs, previous[step])} -> {describe(obs, guide[step])}"
            )
        done = bool(state.step(guide[step]))
        if recompute:
            tail = [] if done else study.play(state, public=True, later=True)[0]
            if tail != trial["tail"]:
                raise ValueError("Different public continuation")
        pos = step + 1
        previous = [*guide[:pos], *trial["tail"]]
        final = i == len(stages) - 1
        won, _ = replay(study.game, entry, previous, "handoff", show=show and final)
        if bool(won) != final:
            raise ValueError("Did not stop at the first winning handoff")
    return {
        "seed": row["seed"],
        "panel": panel,
        "corrections": len(stages),
        "first_turn": stages[0]["turn"],
        "last_turn": stages[-1]["turn"],
        "hp": int(entry.observation()["scalars"][0, study.s["hp"]]),
    }


def summarize(cases):
    counts = [r["corrections"] for r in cases]
    if not counts or min(counts) < 1:
        raise ValueError("Missing correction")
    return {
        "n": len(counts),
        "corrections": {str(k): v for k, v in sorted(Counter(counts).items())},
        "median": median(counts),
        "last_by_turn_3": sum(r["last_turn"] <= 3 for r in cases),
        "first_after_turn_3": sum(r["first_turn"] > 3 for r in cases),
        "one_change": [r["seed"] for r in cases if r["corrections"] == 1],
    }


def verify(root, seed=None, recompute=False):
    study.setup()
    groups = {}
    all_cases = []
    seen = set()
    for stage in STAGES:
        rows = records(root / f"handoff-{stage}.jsonl.gz")
        if seen.intersection(rows):
            raise ValueError("Overlapping groups")
        seen.update(rows)
        cases = []
        for job in jobs(stage):
            key = job[1]["seed"]
            row = rows.pop(key)
            if seed and key != seed:
                continue
            case = verify_case(job, row, recompute=recompute, show=bool(seed))
            if seed:
                return case
            cases.append(case)
        if rows:
            raise ValueError("Unexpected handoff")
        if not seed:
            groups[stage] = summarize(cases)
            all_cases.extend(cases)
    if seed:
        raise ValueError("No matching handoff")
    groups["all"] = summarize(all_cases)
    return {"groups": groups, "cases": all_cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed")
    p.add_argument("--recompute", action="store_true", help="Run the public policy again")
    args = p.parse_args()
    result = verify(args.root, args.seed, args.recompute)
    if (
        args.root == DATA
        and not args.seed
        and result != json.loads((DATA / "handoff.json").read_text(encoding="utf8"))
    ):
        raise ValueError("Changed handoff summary")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result if args.seed else result["groups"], indent=2))


if __name__ == "__main__":
    main()
