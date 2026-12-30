"""Freeze a development choice, compare on untouched starts, and gate promotion."""

import time
from contextlib import contextmanager
from pathlib import Path

from scripts.verify_watcher_lines import replay

from . import battles, panels, public_check, trials
from .files import Elapsed, digest, read, write
from .metrics import gate, relative_to, summarize
from .research import leader

CLAIMS = Path("runs/heart-learning-claims")


class Busy(RuntimeError):
    """Another process is still writing a cohort or campaign."""


@contextmanager
def single_writer(root):
    """OS locks are dropped on process exit, including interrupted experiments."""
    import os

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Busy("Another writer is using this experiment directory") from exc
        yield


@contextmanager
def claim(frozen):
    """The same panel may only compare the same policies, even with a different --root."""
    spec = frozen["plans"]["validation"]
    folder = CLAIMS / spec["character"] / f"{frozen['attempt']:03d}"
    with single_writer(folder):
        trials.commit(
            folder / "pair.json",
            {"plans": frozen["plans"], "policies": [digest(r) for r in frozen["models"]]},
        )
        yield


def development(root, challenger, incumbent, *, through=None):
    """Rebase the development comparison after a promotion, without new sampling."""
    study = root / "study"
    candidates = read(trials.directory(study, challenger) / "development.jsonl.gz")
    control = None
    if incumbent is not None:
        control = read(trials.directory(study, incumbent) / "development.jsonl.gz")
        if len(control) < len(candidates):
            identity = model(root, incumbent)
            for i in reversed(range(incumbent + 1, through or challenger + 1)):
                folder = trials.directory(study, i)
                if model(root, i) != identity:
                    continue
                expanded = read(folder / "development.jsonl.gz")
                if len(expanded) != len(candidates):
                    continue
                if expanded[: len(control)] != control:
                    raise ValueError("Different incumbent development prefix")
                control = expanded
                break
            else:
                raise ValueError("Missing expanded incumbent comparison")
    return relative_to(candidates, control)


def model(root, index):
    if index is None:
        return None
    return read(trials.directory(root / "study", index) / "model.json")


def rechecking(result):
    group = result.get("proposal", {}).get("saturation")
    return bool(group and group["position"] + 1 < len(group["rounds"]))


def selection(root, history, start, incumbent, attempt, plans):
    if not history or rechecking(history[-1]):
        return None
    # A model that has reached a holdout can never try another. A new
    # development cohort can break a zero-kill tie before any holdout opened.
    earlier = {r["model"] for r in history[:start]}
    # Apply the cohort boundary before filtering out ineligible models. The
    # first expanded comparison can itself be an earlier release candidate.
    latest = max(
        (i for i, r in enumerate(history) if "extend_dev" in r.get("proposal", {})), default=0
    )
    eligible = [
        r
        for r in history[max(start, latest) :]
        if r["model"] not in earlier
        or (
            "extended_from" in r
            and incumbent is None
            and all(old["dev"]["net"] <= 0 for old in history[:start])
        )
    ]
    best = leader(eligible)
    if best is None:
        return None
    candidate = best["round"]
    return {
        "attempt": attempt,
        "through": len(history),
        "incumbent": incumbent,
        "candidate": candidate,
        "models": [model(root, i) for i in (incumbent, candidate)],
        "dev": development(root, candidate, incumbent, through=len(history)),
        "plans": plans,
    }


def replay_comparisons(player, source, rows):
    """Reconstruct a single entrance for all comparisons on this start."""
    entry = None
    checked = set()
    for row in rows:
        if (row["seed"], row["index"]) != (source["seed"], source["index"]) or len(
            row["arms"]
        ) != 2:
            raise ValueError("Incomplete or mismatched Heart pair")
        if entry is None:
            entry, _ = player.entrance(source)
        for arm in row["arms"]:
            # Include the stats and JSON types. Even with identical moves,
            # different terminal evidence needs an independent check.
            if len(rows) > 1:
                key = digest(arm)
                if key in checked:
                    continue
                checked.add(key)
            if len(arm["moves"]) != arm["stats"]["calls"]:
                raise ValueError("Missing public decisions")
            replay(player.game, entry, arm["moves"], "release", arm["stats"], check_overflow=True)


def replay_pairs(player, sources, pairs):
    """Fail closed on missing starts, invalid moves or altered terminal evidence."""
    for source, row in zip(sources, pairs, strict=True):
        replay_comparisons(player, source, [row])


def collect_prefix(cohort, spec, device, pool):
    # A separate producer can stage the common prefix in parallel with development.
    # Wait on its OS lock. If it exits early, collect resumes from complete blocks.
    waiting = False
    while True:
        try:
            with single_writer(cohort):
                return panels.collect(cohort, spec, device, pool=pool)
        except Busy:
            if not waiting:
                print("waiting for common prefix", spec["split"], flush=True)
                waiting = True
            time.sleep(20)


def measure(root, folder, frozen, split, workers, device):
    spec = frozen["plans"][split]
    character = spec["character"]
    # The first campaign can collect the fixed common prefixes before selection.
    cohort = (root if frozen["attempt"] == 1 else folder) / split
    destination = folder / split
    path = destination / "pairs.jsonl.gz"
    with battles.executor(workers, character) as pool:
        cases, costs = collect_prefix(cohort, spec, device, pool)
        trials.commit(destination / "binding.json", {"selection": digest(frozen), "cohort": costs})
        timer = Elapsed(destination / "comparison-time.json")
        if not path.exists():
            jobs = [(source, frozen["models"]) for source in cases]
            pairs = trials.cached(pool, battles.compare, jobs, destination / "public", timer=timer)
            write(path, pairs)
    pairs = read(path)
    replay_pairs(battles.Battles(character), cases, pairs)
    report = summarize(pairs, starts=spec["n"])
    if report["entrances"] != costs["reached"]["56"]:
        raise ValueError("The Heart denominator changed")
    outcome = destination / "report.json"
    seconds = read(outcome)["wall_seconds"] if outcome.exists() else timer.checkpoint(done=True)
    report.update(cohort=costs, pairs=digest(pairs), wall_seconds=seconds)
    trials.commit(outcome, report)
    print(split, report, flush=True)
    return report


def decide(root, folder, frozen, workers, device):
    """Bind before opening either split. Do not feed outcomes back into training."""
    trials.commit(folder / "selection.json", frozen)
    path = folder / "public-check.json"
    check = read(path) if path.is_file() else None
    if check is not None and check["selection"] != digest(frozen):
        raise ValueError("Different public check binding")
    dev = frozen["dev"]
    validation = final = None
    if dev["net"] > 0:
        validation = measure(root, folder, frozen, "validation", workers, device)
    if validation and validation["net"] > 0:
        final = measure(root, folder, frozen, "final", workers, device)
    decision = gate(dev, validation, final, frozen["attempt"])
    if check is not None:
        decision["public_check"] = digest(check)
    decision.update(
        selection=digest(frozen),
        through=frozen["through"],
        validation=digest(validation),
        final=digest(final),
        active=frozen["candidate"] if decision["promote"] else frozen["incumbent"],
    )
    trials.commit(folder / "decision.json", decision)
    return decision


def checked_decision(root, folder, attempt, pair, previous):
    """A registry pointer can only name a model in a complete, checked release."""
    frozen = read(folder / "selection.json")
    decision = read(folder / "decision.json")
    if (
        decision["selection"] != digest(frozen)
        or not 0 <= frozen["candidate"] < frozen["through"]
        or frozen["attempt"] != attempt
        or frozen["plans"] != pair
        or frozen["incumbent"] != previous
        or frozen["models"] != [model(root, i) for i in (previous, frozen["candidate"])]
        or development(root, frozen["candidate"], previous, through=frozen["through"])
        != frozen["dev"]
        or frozen["through"] != decision["through"]
    ):
        raise ValueError("Release history changed")
    # Checks run retrospectively on earlier releases do not change their decisions.
    if "public_check" in decision:
        path = folder / "public-check.json"
        if not path.is_file() or digest(read(path)) != decision["public_check"]:
            raise ValueError("Missing or changed public check")
    reports = checked_reports(folder, frozen)
    if any(digest(report) != decision[split] for split, report in reports.items()):
        raise ValueError("Changed evaluation report")
    if (frozen["dev"]["net"] > 0) != (reports["validation"] is not None) or (
        bool(reports["validation"] and reports["validation"]["net"] > 0)
        != (reports["final"] is not None)
    ):
        raise ValueError("Incomplete release panels")
    expected = gate(frozen["dev"], reports["validation"], reports["final"], attempt)
    expected["active"] = frozen["candidate"] if expected["promote"] else previous
    if any(decision[key] != value for key, value in expected.items()):
        raise ValueError("Inconsistent model promotion")
    return decision


def checked_reports(folder, frozen):
    """Check completed comparisons only. Never open a staged, unmeasured panel."""
    reports = {}
    allowed = frozen["dev"]["net"] > 0
    for split in ("validation", "final"):
        destination = folder / split
        path = destination / "report.json"
        if path.exists() and not allowed:
            raise ValueError("An evaluation panel was opened without a prior gain")
        report = read(path) if path.exists() else None
        if report is not None:
            pairs = read(destination / "pairs.jsonl.gz")
            stats = summarize(pairs, starts=frozen["plans"][split]["n"])
            if (
                report["pairs"] != digest(pairs)
                or any(report[key] != value for key, value in stats.items())
                or report["entrances"] != report["cohort"]["reached"]["56"]
                or read(destination / "binding.json")
                != {"selection": digest(frozen), "cohort": report["cohort"]}
            ):
                raise ValueError("Changed release evidence")
        reports[split] = report
        allowed = report is not None and report["net"] > 0
    return reports


def approved(root, character, cycles):
    if cycles < 1:
        raise ValueError("No completed evaluation")
    active = None
    through = 0
    for attempt in range(1, cycles + 1):
        folder = root / "cycles" / f"{attempt:03d}"
        plans = {role: panels.plan(character, role, attempt) for role in ("validation", "final")}
        decision = checked_decision(root, folder, attempt, plans, active)
        if read(folder / "selection.json")["candidate"] < through:
            raise ValueError("Reusing an earlier release candidate")
        active, through = decision["active"], decision["through"]
    return active


def next_target(study, completed, rounds):
    """Skip completed budgets of recorded policies or incomplete ceiling comparisons."""
    target = completed + rounds
    while (trials.directory(study, target - 1) / "result.json").is_file():
        window = [
            read(trials.directory(study, i) / "result.json") for i in range(completed, target)
        ]
        if not rechecking(window[-1]) and any(
            row.get("reused_from") is None and "saturation" not in row.get("proposal", {})
            for row in window
        ):
            break
        completed = target
        target += rounds
    return target


def advance(root, train, dev, completed, active, plans, *, rounds, empty_windows, **options):
    """Continue after an entirely reused budget, without opening or spending a holdout."""
    study = root / "study"
    attempt, pair = len(plans), plans[-1]
    selection_path = root / f"cycles/{attempt:03d}/selection.json"
    pending = read(selection_path) if selection_path.exists() else None
    target = pending["through"] if pending is not None else next_target(study, completed, rounds)
    for window in range(empty_windows):
        while True:
            history = trials.run(
                study,
                train,
                dev,
                pair["validation"]["character"],
                rounds=target,
                plans=plans,
                **options,
            )
            if pending or not history or not rechecking(history[-1]) or len(history) != target:
                break
            # Finish the fixed list together, even for a one-round budget.
            # It would be premature to select among a subset of the ties.
            group = history[-1]["proposal"]["saturation"]
            target += len(group["rounds"]) - group["position"] - 1
        frozen = selection(root, history, completed, active, attempt, pair)
        if pending is not None and frozen != pending:
            raise ValueError("Changed pending selection")
        if frozen is not None or len(history) != target or window + 1 == empty_windows:
            return frozen
        following = next_target(study, completed, rounds)
        if following <= target:
            return None
        print("no new policy through", target, "continuing to", following, flush=True)
        target = following


def campaign(
    root,
    character,
    train,
    dev,
    *,
    cycles,
    rounds,
    batch,
    workers,
    device,
    freeze=False,
    empty_windows=2,
    after_decision=None,
):
    """Targets are cumulative. Repeating the command resumes the current cycle."""
    plans = []
    active = None
    completed = 0
    if min(rounds, batch, workers, cycles, empty_windows) < 1:
        raise ValueError("Positive experiment budgets required")
    if (root / "cycles" / f"{cycles + 1:03d}" / "decision.json").exists():
        raise ValueError("Cannot roll back a completed campaign")
    registered = read(root / "registry.json")["cycle"] if (root / "registry.json").exists() else 0
    if registered > cycles:
        raise ValueError("Cannot roll back a registered campaign")
    trials.commit(
        root / "campaign.json",
        {"character": character, "train": digest(train), "dev": digest(dev), "batch": batch},
    )
    for attempt in range(1, cycles + 1):
        folder = root / "cycles" / f"{attempt:03d}"
        pair = {role: panels.plan(character, role, attempt) for role in ("validation", "final")}
        plans.append(pair)
        if not (folder / "decision.json").exists():
            panels.check_splits(character, train, dev, plans)
            frozen = advance(
                root,
                train,
                dev,
                completed,
                active,
                plans,
                rounds=rounds,
                empty_windows=empty_windows,
                batch=batch,
                workers=workers,
                device=device,
            )
            if frozen is None:
                print("No further distinct experiments on this training cohort", flush=True)
                break
            with claim(frozen):
                # A crash inside the check must resume this same selection,
                # even when the next invocation changes its round budget.
                trials.commit(folder / "selection.json", frozen)
                public_check.ensure(root, folder, dev, frozen)
                if freeze:
                    print(
                        "frozen", attempt, digest(frozen), "round", frozen["candidate"], flush=True
                    )
                    return active
                decide(root, folder, frozen, workers, device)
        decision = checked_decision(root, folder, attempt, pair, active)
        active = decision["active"]
        completed = decision["through"]
        print("release", attempt, decision, flush=True)
        if attempt >= registered:
            write(
                root / "registry.json",
                {
                    "character": character,
                    "round": active,
                    "model": model(root, active),
                    "cycle": attempt,
                    "completed_rounds": completed,
                },
            )
        # The decision is durable even if the secondary comparison is interrupted.
        if after_decision is not None:
            after_decision(attempt)
    return active
