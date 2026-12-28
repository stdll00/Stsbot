"""Ask three public planners at every decision on a fixed continued trajectory."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import records
from scripts.watcher_coverage import planner
from scripts.watcher_fresh import PLAN, ROOT
from scripts.watcher_fresh_battles import PUBLIC
from scripts.watcher_fresh_remaining import lookup
from scripts.watcher_interventions import one_move
from scripts.watcher_proofs import save
from stsbot.a20.review import restore

METHODS = PUBLIC[1:]


def jobs(root=PLAN.parent):
    entries, _, _ = lookup(root)
    battles = records(root / "battles.jsonl.gz")
    controls = json.loads((root / "first.json").read_text(encoding="utf8"))["controls"]
    for seed, source in entries.items():
        policies = battles.pop(seed)["public"]
        prior = controls.pop(seed, None)
        if bool(policies["continued"]["stats"]["win"]) != (prior is not None):
            raise ValueError("Unexpected control")
        yield source, policies, prior
    if battles or controls:
        raise ValueError("Different set of entrances")


def choose(beam, obs, turn):
    beam.turns = 4 - turn if turn <= 3 else 2
    move = beam.choose()
    if move is None:
        move = study.pulse(obs, int(obs["scalars"][study.s["decision_kind"]]))
    return int(move)


def propose(entry, policies):
    """Only follow continued. A challenger must be queried anew after it diverges."""
    state = entry.copy()
    reference = policies["continued"]["moves"]
    beams = {name: planner(name) for name in METHODS}
    diverged = set()
    proposals = {name: [] for name in METHODS}
    turns = []
    for i, played in enumerate(reference):
        obs = {k: v[0] for k, v in state.observation().items()}
        scalars = obs["scalars"]
        turn = int(scalars[study.s["turn"]])
        if scalars[study.s["floor"]] != 56 or scalars[study.s["obs_overflow"]]:
            raise ValueError("Missing Heart observation")
        turns.append(turn)
        if diverged:
            restore(study.game, state.copy())
        for name, beam in beams.items():
            # Up to and including the first disagreement, the action was already saved.
            move = choose(beam, obs, turn) if name in diverged else policies[name]["moves"][i]
            if not 0 <= move < len(obs["mask"]) or not obs["mask"][move]:
                raise ValueError("Invalid proposal")
            proposals[name].append(move)
            if move != played:
                diverged.add(name)
        if not obs["mask"][played] or bool(state.step(played)) != (i + 1 == len(reference)):
            raise ValueError("Different reference trajectory")
    if state.truncated or (state.terminal == "VICTORY") != bool(
        policies["continued"]["stats"]["win"]
    ):
        raise ValueError("Different reference outcome")
    return turns, proposals


def nominated(reference, proposals):
    return sorted(
        {
            (i, choice)
            for name in METHODS
            for i, (action, choice) in enumerate(zip(reference, proposals[name], strict=True))
            if action != choice
        }
    )


def solve(job):
    source, policies, saved = job
    entry = study.entrance(source)
    turns, proposals = propose(entry, policies)
    result = {"seed": source["seed"], "turns": turns, "proposals": proposals}
    if saved is not None:
        # Covered losses already have every outcome; evaluate the omitted wins too.
        reference = policies["continued"]["moves"]
        known = {(b["step"] - 1, b["action"]) for b in saved}
        requested = nominated(reference, proposals)
        if not known <= set(requested):
            raise ValueError("Missing original control")
        result["extra"] = [
            one_move(entry, reference, i, move, keep_losses=True)
            for i, move in requested
            if (i, move) not in known
        ]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PLAN.parent)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, default=ROOT / "advice.jsonl.gz")
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=study.setup) as pool:
        save(args.output, pool.map(solve, jobs(args.root)))


if __name__ == "__main__":
    main()
