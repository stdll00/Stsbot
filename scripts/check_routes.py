"""Verify the Watcher v1.12 deck and v1.13 double-boss comparisons."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sts_env import train_seed

from scripts import check_offers as offers
from scripts import check_supplies as supplies
from scripts import seed_audit
from scripts.model_versions import (
    DOUBLE_VALUES,
    MODELS,
    WATCHER_RETRAINED,
    check_versions,
    deck_release,
)
from scripts.play_browser import parse_seed
from scripts.train_city import fold_of
from scripts.version_stats import paired_interval
from stsbot.a20.environment import Runs

DECK = Path("experiments/deck-v1.12")
BOSS = Path("experiments/boss-v1.13")
HERO = supplies.HERO
read = supplies.read


def development():
    """Check the decision to keep the inexpensive preparation policy against both cohorts."""
    plan = offers.frozen_plan(DECK)
    opts = read(DECK / "arms.json")["options"]
    if plan["previous"] != "v1.11" or plan["development"]["starts"] != 6144:
        raise ValueError("Unexpected development plan")
    previous = {r["seed"]: r for r in seed_audit.read_rows(supplies.ROOT / "training.jsonl.gz")}
    added = {
        train_seed(plan["development"]["master"], 0, i)
        for i in range(plan["development"]["starts"])
    }
    if not added.isdisjoint(previous):
        raise ValueError("Overlapping training cohorts")
    scores = {tag: [[], []] for tag in ("base", *opts)}
    seen = set()
    schema = Runs(1, 0, character=HERO).schema
    for row in seed_audit.read_rows(DECK / "training.jsonl.gz"):
        seed, prefix, branches = row["seed"], row["prefix"], row["branches"]
        if seed in seen or fold_of(seed) == "test" or branches.keys() != scores.keys():
            raise ValueError("Invalid training seed or candidates")
        seen.add(seed)
        if seed in previous:
            source = previous[seed]
            if prefix != source["prefix"] or any(
                branches[tag] != source["branches"][old]
                for tag, old in (("base", "base"), ("deck", "thin"))
            ):
                raise ValueError("Changed previous cohort")
        elif seed not in added:
            raise ValueError("Unknown development parent")
        for tag, suffix in branches.items():
            start, _, measures = supplies.replay(schema, seed, prefix + suffix)
            if start != len(prefix):
                raise ValueError("Changed development prefix")
            scores[tag][int(seed in added)].append(measures)
    if not previous.keys() <= seen or len(seen & added) != 40:
        raise ValueError("Incomplete development comparison")
    totals = {t: [supplies.totals(np.array(v)) for v in pair] for t, pair in scores.items()}
    if totals != read(DECK / "selection.json")["totals"]:
        raise ValueError("Wrong development scores")
    return plan


def assignments(deck, boss):
    """Keep all three pairs of draws separate and exclude earlier benchmark seeds."""
    earlier = supplies.assignments(read(supplies.ROOT / "plan.json"))
    deck_draws = supplies.assignments(deck, candidate="v1.12")
    boss_draws = supplies.assignments(boss, candidate="v1.13", baseline="v1.12", first=50)
    all_jobs = earlier + deck_draws + boss_draws
    if len({k[-1] for k in all_jobs}) != len(all_jobs):
        raise ValueError("Overlap between the Watcher evaluation draws")
    return deck_draws, boss_draws


def validate_weights(plan):
    training = read(BOSS / "training.json")
    selection = read(BOSS / "selection.json")
    history = list(seed_audit.read_rows(BOSS / "history.jsonl.gz"))
    if (
        len(history) != training["blocks"]
        or sum(row["fit"] for row in history) != training["fit_parents"]
        or sum(row["turns"] for row in history) != training["turns"]
        or any(row["block"] != i for i, row in enumerate(history))
        or training["base"] != hashlib.sha256(DOUBLE_VALUES[HERO].read_bytes()).hexdigest()
        or training["policy"] != hashlib.sha256(MODELS[HERO].read_bytes()).hexdigest()
    ):
        raise ValueError("Inconsistent training history")
    candidates = [min(history[:n], key=lambda r: r["score"]) for n in (12, 48, 120, len(history))]
    if [r["checkpoint"] for r in selection["records"]] != candidates or selection["count"] != 256:
        raise ValueError("Inconsistent checkpoint selection")

    def rank(record):
        floors = record["floors"]
        retained = all(floors[f]["candidate"] >= floors[f]["baseline"] for f in ("55", "56", "57"))
        return (
            retained,
            floors["57"]["candidate"],
            floors["55"]["candidate"],
            floors["56"]["candidate"],
            record["hp"],
            -record["checkpoint"]["score"],
        )

    best = max(selection["records"], key=rank)
    chosen = selection["pick"]
    digest = hashlib.sha256(WATCHER_RETRAINED.read_bytes()).hexdigest()
    if (
        plan["double"] != {"block": 168, "sha256": digest}
        or chosen != best["checkpoint"]
        or selection["retained_dev_counts"] != rank(best)[0]
        or chosen["block"] != plan["double"]["block"]
        or chosen["sha256"] != digest
        or training["starts"] != training["blocks"] * training["size"]
        or not 0 <= chosen["block"] < training["blocks"]
    ):
        raise ValueError("Wrong double boss checkpoint")


def examples(spec, *, hero=HERO):
    pairs = {}
    for e in spec["examples"]:
        file = Path("experiments") / ("browser-" + spec["version"]) / f"match-{e['seed']}.json.gz"
        with gzip.open(file) as f:
            runs = json.load(f)
        seed = int(parse_seed(e["seed"]))
        if [r["version"] for r in runs] != [e["from"], spec["version"]] or any(
            int(r["seed"]) != seed or r["hero"] != hero for r in runs
        ):
            raise ValueError("Wrong replay or version")
        left, right = [[m["chosen"] for m in r["frames"]] for r in runs]
        step = next(i for i, (a, b) in enumerate(zip(left, right, strict=False)) if a != b)
        floor = runs[1]["frames"][step]["floor"]
        if [step, floor, runs[1]["hp"]] != e["fork"]:
            raise ValueError("Wrong replay fork")
        pairs[seed] = e["from"], left, right
    return pairs


def deck_scores(schema, seed, row, samples):
    a, b = row["actions"]
    b = a if b is None else b
    start, _, base = supplies.replay(schema, seed, a)
    old = a[:start] + row["previous"]
    _, left, previous = supplies.replay(schema, seed, old)
    _, right, new = supplies.replay(schema, seed, b)
    if (
        a[:start] != b[:start]
        or old[:left] != b[:right]
        or row["floors"] != [55 + s[0] + s[3] for s in (base, new)]
        or row["hearts"] != [base[3], new[3]]
    ):
        raise ValueError("Preparation or outcome mismatch")
    if seed in samples:
        version, before, after = samples.pop(seed)
        if before != (old if version == "v1.11" else a) or after != b:
            raise ValueError("Wrong deck example")
    return [base, previous, new]


def boss_scores(schema, seed, row, samples):
    a, b = row["actions"]
    b = a if b is None else b
    if seed in samples and samples.pop(seed) != ("v1.12", a, b):
        raise ValueError("Wrong boss example")
    values = []
    for floor, moves in zip(row["floors"], [a, b], strict=True):
        hp = potions = 0
        if floor >= 53:
            _, _, (reached, hp, potions, won) = supplies.replay(schema, seed, moves)
            if floor != 55 + reached + won:
                raise ValueError("Wrong outcome after boss pair")
        values.append([floor, hp, potions])
    return values


def boss_report(n, pairs):
    values = np.array(pairs)
    floors = {}
    for threshold in (51, 55, 56, 57):
        a, b = (values[:, :, 0] >= threshold).T
        floors[str(threshold)] = [int(x.sum()) for x in (a, b, b & ~a, a & ~b)]
    _, after, gain, loss = floors["55"]
    # Holding the set of Heart arrivals constant separates HP from new arrivals.
    common = values[(values[:, :, 0] >= 56).all(axis=1)]
    before_hp, after_hp = common[:, :, 1].T
    return {
        "starts": n,
        "entrances": len(pairs),
        "floors": floors,
        "interval": paired_interval((after, gain, loss), len(pairs)).round(2).tolist(),
        "common": {
            "count": len(common),
            "hp": common[:, :, 1].sum(0).tolist(),
            "increased": int((after_hp > before_hp).sum()),
            "decreased": int((after_hp < before_hp).sum()),
            "wins": (common[:, :, 0] >= 57).sum(0).tolist(),
        },
        "hp": values[:, :, 1].sum(0).tolist(),
        "potions": values[:, :, 2].sum(0).tolist(),
    }


def reports(root, jobs, spec=None):
    schema = Runs(1, 0, character=HERO).schema
    samples = examples(spec) if spec else {}
    plan = read(root / "plan.json")
    panels = {name: [] for name in plan["masters"]}
    score, report = (deck_scores, offers.report) if root == DECK else (boss_scores, boss_report)
    for job, r in zip(jobs, seed_audit.read_rows(root / "rows.jsonl.gz"), strict=True):
        if job != seed_audit.row_key(r):
            raise ValueError("Unexpected replay seed")
        if r["floors"][0] >= plan["first"]:
            panels[job[0]].append(score(schema, job[-1], r, samples))
        elif (
            r["actions"][1] is not None
            or r["floors"][1] != r["floors"][0]
            or r["hearts"] != [0, 0]
            or "previous" in r
        ):
            raise ValueError("Changed a run before the trial started")
    if samples:
        raise ValueError("Example not in evaluation")
    return {
        "combined": report(len(jobs), [row for group in panels.values() for row in group]),
        "draws": [report(plan["count"], rows) for rows in panels.values()],
    }


def check_reports():
    info = check_versions()
    deck = development()
    if deck["settings"] != deck_release(info, HERO)["search"]["supplies"]:
        raise ValueError("Preparation settings changed after selection")
    boss = read(BOSS / "plan.json")
    validate_weights(boss)
    one, two = assignments(deck, boss)
    for root, jobs, key in ((DECK, one, "deckTrial"), (BOSS, two, "bossTrial")):
        spec = info[key][HERO]
        if reports(root, jobs, spec) != spec["report"]:
            raise ValueError(f"Wrong published comparison for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also replay all starts from Neow")
    args = parser.parse_args()
    check_reports()
    print("Checked development, examples, checkpoint and both independent experiments", flush=True)
    if args.full:
        for root in (DECK, BOSS):
            first = read(root / "plan.json")["first"]
            seed_audit.replay(
                seed_audit.read_rows(root / "rows.jsonl.gz"), shared_until={HERO: first}
            )
            print("Replayed", root, flush=True)


if __name__ == "__main__":
    main()
