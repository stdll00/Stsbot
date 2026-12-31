"""One resumable chain of diagnosis, branching, fitting and public development play."""

import time
from itertools import islice
from pathlib import Path

import torch

from stsbot.a20.heart_value import Search, ValueModel

from . import battles, limits, robustness, silent_teacher, stances, teacher
from .files import Elapsed, digest, read, write
from .fit import compare_targets, encode, fit
from .metrics import relative_to, summarize
from .research import (
    diagnose,
    extend_survivors,
    inherited,
    leader,
    lesson,
    propose,
    public_comparison,
    public_pair,
    separate_targets,
    split_source,
    verdict,
    warning_target,
    widen_on_warning,
)


def cached(pool, function, jobs, folder, *, group=12, timer=None):
    """Only reuse complete groups of identical jobs, in their original order."""
    pending = []
    parts = []
    for i in range(0, len(jobs), group):
        part = jobs[i : i + group]
        key = digest([function.__name__, part])
        path = folder / f"{i:06d}-{key}.jsonl.gz"
        missing = not path.exists()
        parts.append((path, len(part), missing))
        if missing:
            pending.extend(part)
    # Let workers start later groups while long fights in this one finish.
    fresh = pool.map(function, pending)
    output = []
    for i, (path, size, missing) in enumerate(parts):
        if missing:
            write(path, list(islice(fresh, size)))
            if timer:
                timer.checkpoint()
        rows = read(path)
        if len(rows) != size:
            raise ValueError("Incomplete experiment block")
        output.extend(rows)
        if i % 4 == 0 or len(output) == len(jobs):
            print(folder.name, len(output), "/", len(jobs), flush=True)
    return output


def bootstrap(case):
    return encode(teacher.archive_example(case))


def discover(job):
    return encode(teacher.discover(job))


def confirm(job):
    return encode(teacher.confirm(job))


def sweep(job):
    return encode(teacher.sweep(job))


def certify(case):
    return encode(teacher.certify(case))


def contrast(job):
    return encode(teacher.contrast(job))


def commit(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Experiment input changed: {path}")
    else:
        write(path, value)


def directory(root, index):
    return root / "rounds" / f"{index:03d}"


def specialist(root, proposal):
    if "middle_round" in proposal:
        return ValueModel.load(read(directory(root, proposal["middle_round"]) / "model.json"))
    return None


def learns_actions(proposal):
    return (
        proposal["search"].get("advice")
        and "middle_round" not in proposal
        and "extend_dev" not in proposal
        and "saturation" not in proposal
        and not proposal.get("empty_supply")
    )


def learns_endings(proposal):
    return proposal.get("endings") and not proposal.get("fixed_state_weights")


def learns_limits(proposal):
    return learns_endings(proposal) and (proposal.get("study_limits") or proposal.get("limits"))


def checks_choices(proposal):
    return (
        (proposal.get("verified_actions") and proposal.get("fixed_state_weights"))
        or (proposal.get("substitution_limit") and "follow_round" not in proposal)
    ) and learns_actions(proposal)


def choice_jobs(train, evidence, parent, candidate):
    return [
        (source, row, parent, candidate)
        for source, row in teacher.action_jobs(train, evidence, {"verified_actions": True})
    ]


def teacher_counts(rows):
    compared = [r for r in rows if r["method"] == "public comparison"]
    experts = [r["expert"] for r in rows if r["method"] == "silent specialist"]
    return {
        "discoveries": sum(
            r["method"] in ("counterfactual", "silent specialist") and "recorded" in r["wins"]
            for r in rows
        ),
        **(
            {
                "silent_expert": {
                    "wins": sum(r["win"] for r in experts),
                    "checks": sum(r["checks"] for r in experts),
                    "changes": sum(r["changes"] for r in experts),
                    "simulated_calls": sum(r["simulated_calls"] for r in experts),
                    "seconds": round(sum(r["seconds"] for r in experts), 6),
                }
            }
            if experts
            else {}
        ),
        "single_changes": sum(bool(r.get("single") and r["single"]["win"]) for r in rows),
        **(
            {
                "public_comparison": {
                    "fights": len(compared),
                    "gained": sum("public" in r["wins"] for r in compared),
                    "lost": sum("recorded" in r["wins"] for r in compared),
                }
            }
            if compared
            else {}
        ),
        **(
            {"rechecked": sum(len(r.get("continuations", {})) for r in rows)}
            if any("continuations" in r for r in rows)
            else {}
        ),
        "labels": sum(len(r["labels"]) for r in rows),
        "new_pairs": sum(len(r["pairs"]) for r in rows),
        "offline_nodes": sum(
            a["nodes"] for r in rows if "substitution_limit" not in r for a in r.get("attempts", [])
        ),
        **(
            {"substitutions": sum(len(r["attempts"]) for r in rows if "substitution_limit" in r)}
            if any("substitution_limit" in r for r in rows)
            else {}
        ),
        **(
            {"double_changes": sum(bool(r.get("double")) for r in rows)}
            if any("followup" in r for r in rows)
            else {}
        ),
    }


def review(root, history, result):
    previous = comparison_leader(history, result["proposal"])
    control = prior = None
    if previous and previous["dev"]["net"] > 0:
        prior = previous["round"]
        control = read(directory(root, prior) / "development.jsonl.gz")
    pairs = read(directory(root, result["round"]) / "development.jsonl.gz")
    return lesson(relative_to(pairs, control), prior, result)


def comparison_leader(history, proposal):
    # On the first expanded cohort only the reference and this model have
    # played all starts. A shorter, perfect record cannot serve as the control.
    if "extend_dev" in proposal:
        return None
    return leader(history)


def public_plays(root, rounds, parent):
    """Reuse only the original public plays made by the requested model."""
    arms = {}
    for i in rounds:
        folder = directory(root, i)
        result = read(folder / "result.json")
        rows = read(folder / "teacher.jsonl.gz")
        if result["proposal"].get("parent") != parent or digest(rows) != result["teacher"]:
            raise ValueError("Inconsistent public training history")
        for row in rows:
            if row["method"] not in ("counterfactual", "known witness confirmation"):
                raise ValueError("Expected an unmodified training play")
            if not row.get("public") or row["seed"] in arms:
                raise ValueError("Missing or duplicate public training play")
            arms[row["seed"]] = row["public"]
    return arms


def comparison_proposal(root, history, character):
    pair = public_pair(history, character)
    if not pair:
        return None
    prior, newer = pair

    def development(result):
        rows = read(directory(root, result["round"]) / "development.jsonl.gz")
        if digest(rows) != result["development"]:
            raise ValueError("Changed development comparison")
        return rows

    report = relative_to(development(newer), development(prior))
    rounds = [
        r["round"]
        for r in history[: newer["round"]]
        if r["proposal"].get("parent") == prior["round"]
        and ("width" in r["proposal"] or r["proposal"].get("confirm"))
    ]
    already_played = {
        seed
        for r in history
        if r["proposal"].get("parent") == newer["round"]
        and ("width" in r["proposal"] or r["proposal"].get("confirm"))
        for seed in r["proposal"]["seeds"]
    }
    earlier = public_plays(root, rounds, prior["round"])
    seeds = [s for s in earlier if s not in already_played]
    return public_comparison(prior, newer, report, rounds, seeds)


def earlier_substitutions(root, history, character):
    """Spend one more budget on untested earlier moves when fresh fights stall."""
    if character not in ("silent", "defect") or any(
        r["dev"][arm]["kills"] for r in history for arm in ("incumbent", "candidate")
    ):
        return None
    sweeps = [r for r in history if "follow_round" in r["proposal"]]
    success = next((r for r in reversed(sweeps) if r.get("double_changes")), None)
    if not success:
        return None
    # One extension per new successful ordinary sweep. An extension cannot
    # justify more extensions by itself.
    if any("continue_sweep" in r["proposal"] and r["round"] >= success["round"] for r in sweeps):
        return None
    stalled = [r for r in sweeps if r["round"] > success["round"] and r["substitutions"]]
    if len(stalled) < 3:
        return None
    options = []
    for trial in [success, *stalled]:
        index = trial["round"]
        rows = read(directory(root, index) / "teacher.jsonl.gz")
        if digest(rows) != trial["teacher"]:
            raise ValueError("Substitution evidence changed")
        for row in rows:
            attempts = row["attempts"]
            first = row["followup"]
            if (
                not row["double"]
                and len(attempts) == row["substitution_limit"]
                and attempts[-1]["step"] > first["step"] + 1
            ):
                options.append((first["boss_before_last"], index, row))
    if not options:
        return None
    hp, index, row = min(options, key=lambda item: item[:2])
    parent = leader(history)
    original = parent["proposal"]
    return {
        "question": "Can untried earlier second changes finish the closest surviving training line?",
        "evidence": {
            "success": success["round"],
            "stalled": [r["round"] for r in stalled],
            "boss_before_last": hp,
            "previous_step": row["attempts"][-1]["step"],
        },
        "follow_round": history[index]["proposal"]["follow_round"],
        "continue_sweep": index,
        "substitution_limit": row["substitution_limit"],
        "seeds": [row["seed"]],
        "parent": parent["round"],
        "focus": original["focus"],
        "search": original["search"],
        "penalty": original["penalty"],
        **inherited(original),
    }


def next_experiment(root, pool, train, dev, history, used, batch, character):
    """Use saved development moves for targeted diagnostics, never a release panel."""
    from .cohorts import development_trial

    extend = development_trial(character, dev, history)
    if extend:
        return extend
    if character == "silent":
        trial = silent_teacher.propose(train, history)
        if trial:
            return trial
    if history and history[-1]["proposal"].get("substitution_limit"):
        parent = history[-1]
        rows = read(directory(root, parent["round"]) / "teacher.jsonl.gz")
        extended = {
            row["seed"]: len(candidates)
            for row in rows
            if (candidates := teacher.surviving_attempts(train[row["seed"]], row))
        }
        follow = extend_survivors(parent, extended)
        if follow:
            return follow
    earlier = earlier_substitutions(root, history, character)
    if earlier:
        return earlier
    extra = stances.target(history, character)
    target = extra or warning_target(history, character)
    if target:
        folder = directory(root, target["round"])
        rows = read(folder / "development.jsonl.gz")
        if [r["seed"] for r in rows] != list(dev) or digest(rows) != target["development"]:
            raise ValueError("Changed development cohort for loss diagnosis")
        jobs = [(dev[r["seed"]]["source"], r["arms"][1]) for r in rows]
        if extra:
            proposal = stances.propose(target, pool.map(battles.stance_history, jobs))
        else:
            proposal = widen_on_warning(target, pool.map(battles.warning_history, jobs))
        if proposal:
            return proposal
    source = split_source(history, character)
    if source:
        starts = [
            row
            for i in range(source["round"] + 1)
            for row in read(directory(root, i) / "teacher.jsonl.gz")
        ]
        endings = read(directory(root, source["round"]) / "endings.jsonl.gz")
        if digest(endings) != source["endings"]:
            raise ValueError("Changed training targets")
        proposal = separate_targets(history, source, compare_targets(starts, endings))
        if proposal:
            return proposal
    return comparison_proposal(root, history, character) or propose(
        train, history, used, batch, character=character
    )


def prior_probes(root, proposal):
    sources = []
    for key in ("follow_round", "continue_sweep"):
        if key in proposal:
            rows = read(directory(root, proposal[key]) / "teacher.jsonl.gz")
            sources.append({row["seed"]: row for row in rows})
    return {seed: tuple(source[seed] for source in sources) for seed in proposal["seeds"]}


def no_new_examples(proposal, rows, resampling=None):
    if resampling is not None:
        if rows:
            raise ValueError("Resampling must isolate the change in training examples")
        return not resampling["comparison"]["improves"]
    if "extend_dev" in proposal or "saturation" in proposal:
        if rows:
            raise ValueError("Development observations cannot be teacher examples")
        return True
    if proposal.get("empty_supply"):
        if rows:
            raise ValueError("Unexpected evidence for an empty training refill")
        return True
    follow = proposal.get("silent_expert") or any(
        key in proposal for key in ("follow_round", "fresh_sweep", "contrast", "discovery_phase")
    )
    return follow and not any(r["labels"] for r in rows)


def reuse_source(history, identity):
    previous = [r for r in history if r["model"] == identity]
    return max(previous, key=lambda r: r["dev"]["entrances"], default=None)


def check_development(pairs, dev, incumbent, *, prefix=False):
    """A saved comparison must still cover the same starts and reference decisions."""
    expected = list(dev)
    if prefix:
        expected = expected[: len(pairs)]
    if [r["seed"] for r in pairs] != expected or any(
        r["index"] != dev[s]["source"]["index"]
        or len(r["arms"]) != 2
        or r["arms"][0] != incumbent[s]
        for s, r in zip(expected, pairs, strict=True)
    ):
        raise ValueError("Development prefix changed")


def public_scores(root, folder, pool, dev, incumbent, history, record, timer, *, proposal=None):
    """Evaluate only new or affected development games. Release panels never use this cache."""
    ref = reuse_source(history, digest(record))
    pairs = []
    reuse = {}
    if ref is not None:
        path = directory(root, ref["round"]) / "development.jsonl.gz"
        pairs = read(path)
        check_development(pairs, dev, incumbent, prefix=True)
        if ref["dev"] != summarize(pairs) or ref["development"] != digest(pairs):
            raise ValueError("Previous development scores changed")
        if len(pairs) == len(dev):
            return pairs, {"reused_from": ref["round"]}
        reuse["extended_from"] = ref["round"]
    retained = {r["seed"]: r for r in pairs}
    if proposal and "stance_coverage" in proposal:
        if ref is not None:
            raise ValueError("Duplicate stance experiment")
        retained, reuse["unchanged_games"] = stances.reusable(root, proposal, record, history)
        if retained.keys() - dev.keys():
            raise ValueError("Different development coverage")
    remaining = [s for s in dev if s not in retained]
    jobs = [(dev[s]["source"], [record]) for s in remaining]
    scores = cached(pool, battles.compare, jobs, folder / "public", timer=timer)
    if [r["seed"] for r in scores] != remaining or any(len(r["arms"]) != 1 for r in scores):
        raise ValueError("Development cohort changed")
    retained.update({r["seed"]: dict(r, arms=[incumbent[r["seed"]], r["arms"][0]]) for r in scores})
    pairs = [retained[s] for s in dev]
    check_development(pairs, dev, incumbent)
    return pairs, reuse


def fitted(folder, character, proposal, evidence, parent, forks, middle, *, partial_rows=None):
    """Resume a completed fit only when all inputs and the learned model still match."""
    path = folder / "fit.json"
    target = folder / "model.json"
    inputs = digest(
        [character, proposal, evidence, parent, forks, middle.export() if middle else None]
    )
    if partial_rows is not None:
        inputs = digest([inputs, partial_rows])
    if path.exists():
        saved = read(path)
        record = read(target)
        if inputs != saved["inputs"] or digest(record) != saved["model"]:
            raise ValueError("Changed fit checkpoint")
        return record, saved["training"], saved["seconds"]
    start = time.perf_counter()
    model, training = fit(
        evidence,
        character,
        Search(**proposal["search"]),
        focus=proposal["focus"],
        penalty=proposal["penalty"],
        parent=ValueModel.load(parent) if parent else None,
        forks=forks,
        fixed=proposal.get("fixed_state_weights", False),
        middle=middle,
        partial_rows=partial_rows,
        study_penalty=proposal.get("study_penalty", False),
        turns=proposal.get("turns", False),
        study_limits=proposal.get("study_limits", False),
        limits=proposal.get("limits", False),
    )
    seconds = round(time.perf_counter() - start, 6)
    record = model.export()
    commit(target, record)
    write(
        path, {"inputs": inputs, "model": digest(record), "training": training, "seconds": seconds}
    )
    return record, training, seconds


def run_trial(
    root,
    pool,
    train,
    dev,
    character,
    history,
    evidence,
    proposal,
    incumbent,
    *,
    diagnosis_seconds=0,
):
    index = len(history)
    folder = directory(root, index)
    commit(folder / "proposal.json", proposal)
    source = proposal.get("resample_from")
    if source == index:
        robustness.collect(root, train, index, pool)
    expert_cases = []
    if proposal.get("silent_expert"):
        if character != "silent":
            raise ValueError("Unexpected Silent specialist trial")
        expert_cases = [train[s] for s in proposal["seeds"]]
        plans = cached(pool, silent_teacher.observe, expert_cases, folder / "specialist", group=1)
    parent = None
    search = Elapsed(folder / "search-time.json")
    labels = folder / "teacher.jsonl.gz"
    if index:
        parent = read(directory(root, proposal["parent"]) / "model.json")
    if index == 0:
        jobs = [r for r in train.values() if r["wins"] and r["losses"]]
        operation = bootstrap
    elif expert_cases:
        jobs = list(zip(expert_cases, plans, strict=True))
        operation = silent_teacher.teach
    elif proposal.get("bootstrap"):
        jobs = [train[s] for s in proposal["seeds"]]
        operation = bootstrap
    elif proposal.get("confirm"):
        jobs = [(train[s], parent) for s in proposal["seeds"]]
        operation = confirm
    elif proposal.get("certify"):
        jobs = [train[s] for s in proposal["seeds"]]
        operation = certify
    elif "contrast" in proposal:
        ref = proposal["contrast"]
        earlier = public_plays(root, ref["rounds"], ref["earlier"])
        jobs = [(train[s]["source"], earlier[s], parent) for s in proposal["seeds"]]
        operation = contrast
    elif proposal.get("substitution_limit"):
        previous = prior_probes(root, proposal)
        jobs = [(train[s], proposal["substitution_limit"], *previous[s]) for s in proposal["seeds"]]
        operation = sweep
    else:
        jobs = [(train[s], parent, proposal["width"], proposal["back"]) for s in proposal["seeds"]]
        operation = discover
    if not labels.exists():
        group = 1 if operation is certify else 4 if operation is contrast else 12
        rows = cached(pool, operation, jobs, folder / "branches", timer=search, group=group)
        write(labels, rows)
    rows = read(labels)
    expected = proposal["seeds"] if index else [r["source"]["seed"] for r in jobs]
    if [r["seed"] for r in rows] != expected:
        raise ValueError("Teacher rows do not match selected training seeds")
    evidence.extend(rows)
    endings = []
    if learns_endings(proposal):
        jobs = teacher.ending_jobs(train, evidence)
        endings = cached(pool, teacher.ending_pairs, jobs, root / "endings", timer=search)
        commit(folder / "endings.jsonl.gz", endings)
    inputs = evidence + endings
    margins = None
    if learns_limits(proposal):
        jobs = limits.jobs(train, evidence, endings)
        margins = cached(pool, limits.contrasts, jobs, root / "limits", timer=search)
        commit(folder / "limits.jsonl.gz", margins)
        inputs = limits.attach(evidence, endings, margins)
    resampling = None
    if source == index:
        inputs, resampling = robustness.assess(root, train, index, pool, inputs, proposal)
    elif source is not None and not proposal.get("fixed_state_weights"):
        inputs = robustness.inherit(root, source, inputs)
    forks = None
    tasks = []
    if learns_actions(proposal):
        tasks = teacher.action_jobs(train, evidence, proposal)
        forks = cached(pool, teacher.action_pairs, tasks, root / "forks", timer=search)
        commit(folder / "actions.jsonl.gz", forks)
    search_seconds = search.checkpoint(done=True)
    if resampling:
        search_seconds += resampling["seconds"]
    if expert_cases:
        # Policy work is measured per fight, including completed blocks on resume.
        search_seconds += sum(plan["seconds"] for plan in plans)
    if no_new_examples(proposal, rows, resampling):
        record, training, fit_seconds = parent, {"unchanged": True, "pairs": 0}, 0.0
        commit(folder / "model.json", record)
    else:
        split = proposal.get("split_values") and learns_endings(proposal)
        record, training, fit_seconds = fitted(
            folder,
            character,
            proposal,
            evidence if split else inputs,
            parent,
            forks,
            specialist(root, proposal),
            partial_rows=endings if split else None,
        )
    transfer = {}
    if checks_choices(proposal):
        timing = Elapsed(folder / "choice-time.json")
        jobs = choice_jobs(train, evidence, parent, record)
        choices = cached(
            pool, teacher.compare_choices, jobs, folder / "choices", group=4, timer=timing
        )
        commit(folder / "choices.jsonl.gz", choices)
        transfer = {
            "choices": digest(choices),
            "choice_stats": teacher.choice_stats(choices),
            "choice_seconds": timing.checkpoint(done=True),
        }
        print("training choices", transfer["choice_stats"], flush=True)
    print("fit", index, training, flush=True)
    development = Elapsed(folder / "development-time.json")
    pairs, reuse = public_scores(
        root, folder, pool, dev, incumbent, history, record, development, proposal=proposal
    )
    write(folder / "development.jsonl.gz", pairs)
    report = summarize(pairs)
    previous = comparison_leader(history, proposal)
    result = {
        "round": index,
        "proposal": proposal,
        "model": digest(record),
        "teacher": digest(rows),
        **transfer,
        **reuse,
        **({"actions": digest(forks)} if forks is not None else {}),
        **({"limits": digest(margins)} if margins is not None else {}),
        **({"resampling": resampling} if resampling is not None else {}),
        **(
            {"endings": digest(endings), "ending_pairs": sum(len(r["pairs"]) for r in endings)}
            if learns_endings(proposal)
            else {}
        ),
        "development": digest(pairs),
        "training": training,
        **teacher_counts(rows),
        "search_seconds": search_seconds,
        **(
            {"diagnosis_seconds": diagnosis_seconds}
            if proposal.get("split_values") or "stance_coverage" in proposal
            else {}
        ),
        "fit_seconds": fit_seconds,
        "development_seconds": development.checkpoint(done=True),
        "dev": report,
        "incremental_kills": report["net"] - max(0, previous["dev"]["net"] if previous else 0),
        "reason": verdict(report),
    }
    write(folder / "result.json", result)
    return result


def run(
    root: Path,
    train,
    dev,
    character,
    *,
    rounds,
    batch,
    workers,
    incumbent=None,
    device=None,
    plans=(),
):
    from .cohorts import broaden, replenish

    if not train or not dev or train.keys() & dev.keys():
        raise ValueError("Empty or overlapping learning and development panels")
    if min(rounds, batch, workers) < 1:
        raise ValueError("Positive experiment budgets required")
    torch.set_num_threads(1)
    if incumbent is None:
        incumbent = {s: case["reference"] for s, case in dev.items()}
    commit(
        root / "experiment.json",
        {
            "character": character,
            "version": 1,
            "batch": batch,
            "train": digest(train),
            "dev": digest(dev),
            "incumbent": digest(incumbent),
            "diagnosis": diagnose(train),
        },
    )
    history, evidence, used = [], [], set()
    initial = train
    original_dev = dev
    train = dict(initial)
    with battles.executor(workers, character) as pool:
        for index in range(rounds):
            folder = directory(root, index)
            start = time.perf_counter()
            proposal = next_experiment(root, pool, train, dev, history, used, batch, character)
            diagnosis_seconds = round(time.perf_counter() - start, 6)
            if not proposal and (device is not None or (folder / "supply").is_dir()):
                proposal = replenish(
                    folder,
                    pool,
                    initial,
                    train,
                    original_dev,
                    character,
                    history,
                    used,
                    batch,
                    device=device,
                    plans=plans,
                )
            if not proposal:
                break
            if "extend_dev" in proposal:
                dev = broaden(
                    folder,
                    pool,
                    initial,
                    original_dev,
                    dev,
                    history,
                    proposal["extend_dev"],
                    device=device,
                    plans=plans,
                )
                incumbent = {**{s: row["reference"] for s, row in dev.items()}, **incumbent}
            print("round", index, proposal["question"], "cases", len(proposal["seeds"]), flush=True)
            if (folder / "result.json").exists():
                result = read(folder / "result.json")
                rows = read(folder / "teacher.jsonl.gz")
                pairs = read(folder / "development.jsonl.gz")
                check_development(pairs, dev, incumbent)
                if proposal.get("resample_from") == index:
                    robustness.check(folder, result["resampling"])
                if (
                    result["round"] != index
                    or result["proposal"] != proposal
                    or read(folder / "proposal.json") != proposal
                    or result["teacher"] != digest(rows)
                    or any(result[k] != v for k, v in teacher_counts(rows).items())
                    or result["model"] != digest(read(folder / "model.json"))
                    or result["development"] != digest(pairs)
                    or result["dev"] != summarize(pairs)
                    or ("resampling" in result) != (proposal.get("resample_from") == index)
                    or bool(learns_limits(proposal)) != ("limits" in result)
                    or (
                        learns_limits(proposal)
                        and result["limits"] != digest(read(folder / "limits.jsonl.gz"))
                    )
                    or (
                        checks_choices(proposal)
                        and result["choices"] != digest(read(folder / "choices.jsonl.gz"))
                    )
                    or (
                        learns_endings(proposal)
                        and result["endings"] != digest(read(folder / "endings.jsonl.gz"))
                    )
                    or (
                        learns_actions(proposal)
                        and result["actions"] != digest(read(folder / "actions.jsonl.gz"))
                    )
                ):
                    raise ValueError("Completed experiment changed")
                evidence.extend(rows)
            else:
                result = run_trial(
                    root,
                    pool,
                    train,
                    dev,
                    character,
                    history,
                    evidence,
                    proposal,
                    incumbent,
                    diagnosis_seconds=diagnosis_seconds,
                )
            commit(folder / "lesson.json", review(root, history, result))
            if not proposal.get("silent_expert"):
                used.update(proposal["seeds"])
            history.append(result)
            print("result", index, result["reason"], result["dev"], flush=True)
    return history
