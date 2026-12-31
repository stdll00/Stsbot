"""Read-only replay of the evidence behind development and release decisions."""

from collections import Counter

import numpy as np

from scripts.verify_watcher_lines import replay
from scripts.watcher_misses import first_difference
from stsbot.a20.heart_value import ValueModel

from . import (
    battles,
    cohorts,
    controls,
    interventions,
    limits,
    panels,
    public_check,
    release,
    robustness,
    silent_teacher,
    stances,
    teacher,
    trials,
)
from .files import digest, read, serialize
from .fit import encode, fit
from .metrics import summarize
from .research import verdict


def check_teacher(job):
    source, row = job
    player = battles.battles
    entry, _ = player.entrance(source)
    labels, pairs = teacher.labels(entry, row["wins"], row["losses"])
    expected = encode(({"labels": labels}, pairs))
    for key in ("labels", "pairs"):
        if Counter(map(serialize, row[key])) != Counter(map(serialize, expected[key])):
            raise ValueError(f"Teacher {key} changed")
    if row.get("single"):
        single = row["single"]
        first = first_difference(row["losses"][0], row["wins"]["recorded"])
        if (
            single["step"] != first + 1
            or single["moves"][: first + 1] != row["wins"]["recorded"][: first + 1]
            or replay(player.game, entry, single["moves"], "single")[0] != single["win"]
        ):
            raise ValueError("Different one-move intervention")
    return len(labels)


def check_intervention(job):
    """A replayed win alone does not establish a one-action intervention.

    Recompute the losing public trajectory as well as every decision after the
    substitution. Only the first disagreement may come from the witness.
    """
    source, row, record = job
    player = battles.battles
    entry, _ = player.entrance(source)
    parent = ValueModel.load(record) if record else None
    original = player.play(entry, parent)
    if original["stats"]["win"] or original["moves"] != row["losses"][0]:
        raise ValueError("Cannot reproduce the losing control")
    if row.get("public") and row["public"]["moves"] != original["moves"]:
        raise ValueError("Different recorded policy")
    if row.get("single"):
        fresh = teacher.handoff(player, entry, original["moves"], row["wins"]["recorded"], parent)
        if not fresh or any(row["single"][key] != fresh[key] for key in ("step", "win", "moves")):
            raise ValueError("Cannot reproduce the public continuation")
    return row["seed"]


def check_harvest(job):
    """Check the baseline and branches acquired before the first fit or a refill."""
    case, reinfer = job
    row = case["search"]
    source, reference = case["source"], case["reference"]
    if (
        row["seed"] != source["seed"]
        or row["method"] != "counterfactual"
        or row["public"] is not None
        or row["wins"] != case["wins"]
        or row["losses"] != case["losses"]
        or reference["stats"]["win"]
        or row["losses"][0] != reference["moves"]
    ):
        raise ValueError("Incorrect baseline counterfactual")
    player = battles.battles
    entry, _ = player.entrance(source)
    replay(
        player.game, entry, reference["moves"], "baseline", reference["stats"], check_overflow=True
    )
    labels, _ = teacher.labels(entry, row["wins"], row["losses"])
    if Counter(map(serialize, labels)) != Counter(map(serialize, row["labels"])):
        raise ValueError("Different initial intervention labels")
    succeeded = bool(row.get("single") and row["single"]["win"])
    if succeeded or reinfer:
        check_intervention((source, row, None))
    return int(succeeded)


def check_certified(job):
    """Re-infer the control once per fight and every winning continuation."""
    case, row = job
    fresh = trials.certify(case)
    if any(row[k] != fresh[k] for k in ("seed", "method", "wins", "losses", "labels", "pairs")):
        raise ValueError("Changed archived substitutions")
    if (
        row["public"]["moves"] != fresh["public"]["moves"]
        or row["continuations"].keys() != fresh["continuations"].keys()
    ):
        raise ValueError("Missing archived controls")
    results = [(row["public"]["stats"], fresh["public"]["stats"])]
    results.extend((row["continuations"][k], stats) for k, stats in fresh["continuations"].items())
    for saved, reference in results:
        if saved.keys() != reference.keys() or any(
            saved[k] != v for k, v in reference.items() if k != "seconds"
        ):
            raise ValueError("Different continuation statistics")
    return len(fresh["wins"])


def check_sweep(job):
    """Account for every baseline substitution, including the losses before a win."""
    case, row, limit, reinfer, *previous = job
    player = battles.battles
    entry, _ = player.entrance(case["source"])
    first, origin, options = teacher.sweep_options(entry, case, limit, previous)
    original = case["reference"]["moves"]
    loss = first["moves"] if first else original
    attempts = row["attempts"]
    success = row["double"] if first else row["single"]
    if (
        row["substitution_limit"] != limit
        or row["public"] is not None
        or row.get("followup") != origin
        or bool(first) != ("double" in row)
        or (first and row["single"] is not None)
        or row["losses"] != ([original, loss] if first else [loss])
        or case["reference"]["stats"]["win"]
        or len(attempts) > len(options)
        or (not success and len(attempts) != len(options))
        or (success and (not attempts or not success["win"]))
        or row["wins"] != ({"recorded": success["moves"]} if success else {})
    ):
        raise ValueError("Incomplete substitution record")
    if first and success:
        if player.play(entry, None)["moves"] != original:
            raise ValueError("Different starting baseline for two changes")
        one = teacher.handoff(player, entry, original, loss, None)
        two = teacher.handoff(player, entry, loss, success["moves"], None)
        if (
            not one
            or one["win"]
            or one["moves"] != loss
            or not two
            or not two["win"]
            or two["moves"] != success["moves"]
            or one["step"] >= two["step"]
        ):
            raise ValueError("Cannot reproduce both public continuations")
    for i, attempt in enumerate(attempts):
        step, turn, action = options[i]
        moves = attempt["moves"]
        won, _ = replay(player.game, entry, moves, "substitution")
        last_win = bool(success and i == len(attempts) - 1)
        if (
            (attempt["step"], attempt["turn"], attempt["action"]) != (step + 1, turn, action)
            or moves[: step + 1] != [*loss[:step], action]
            or won != attempt["win"]
            or won != last_win
            or (last_win and any(attempt[k] != v for k, v in success.items()))
            or attempt["cost"]["calls"] != len(moves) - step - 1
        ):
            raise ValueError("Different one-move result")
        if reinfer and not won:
            check = teacher.handoff(player, entry, loss, moves, None)
            if not check or check["moves"] != moves:
                raise ValueError("Changed baseline continuation")
    return len(attempts)


def check_battle(job):
    source, row, models = job
    player = battles.battles
    release.replay_pairs(player, [source], [row])
    if models is not None:
        fresh = battles.compare((source, models))
        for left, right in zip(row["arms"], fresh["arms"], strict=True):
            if left["moves"] != right["moves"]:
                raise ValueError(f"Public inference changed for {row['seed']}")
    return row["seed"]


def check_comparison(job):
    """Prove the preference is between actual plays, including unchanged outcomes."""
    source, earlier, row, models = job
    wins, losses = teacher.public_lines(earlier, row["public"])
    if (
        row["method"] != "public comparison"
        or row["earlier_win"] != bool(earlier["stats"]["win"])
        or row["wins"] != wins
        or row["losses"] != losses
        or bool(row["single"]) != ("recorded" in wins and bool(row["labels"]))
    ):
        raise ValueError("Invalid public training comparison")
    pair = {"seed": row["seed"], "index": source["index"], "arms": [earlier, row["public"]]}
    return check_battle((source, pair, models))


def check_history(job):
    source, pairs = job
    release.replay_comparisons(battles.battles, source, pairs)
    return source["seed"]


def replay_history(pool, dev, pending):
    """Share only the common prefix within an audit. Keep native episodes local."""
    jobs = [(dev[seed]["source"], pairs) for seed, pairs in pending.items()]
    if list(pool.map(check_history, jobs)) != list(pending):
        raise ValueError("Different development comparison")
    print("verified development replays", sum(map(len, pending.values())), flush=True)
    pending.clear()


def audit_study(pool, root, train, dev, character, reinfer):
    manifest = read(root / "experiment.json")
    if (
        manifest["train"] != digest(train)
        or manifest["dev"] != digest(dev)
        or manifest["character"] != character
        or manifest["incumbent"] != digest({s: r["reference"] for s, r in dev.items()})
    ):
        raise ValueError("Unexpected archive")
    history, evidence, used = [], [], set()
    initial = train
    original_dev = dev
    train = dict(initial)
    pending = {}
    verified_endings = []
    verified_limits = []
    through = 0
    while (folder := trials.directory(root, len(history))).joinpath("result.json").is_file():
        result = read(folder / "result.json")
        proposal = trials.next_experiment(
            root, pool, train, dev, history, used, manifest["batch"], character
        )
        if not proposal:
            proposal = cohorts.replenish(
                folder,
                pool,
                initial,
                train,
                original_dev,
                character,
                history,
                used,
                manifest["batch"],
            )
        if "extend_dev" in proposal:
            dev = cohorts.broaden(
                folder, pool, initial, original_dev, dev, history, proposal["extend_dev"]
            )
        record = read(folder / "model.json")
        rows = read(folder / "teacher.jsonl.gz")
        pairs = read(folder / "development.jsonl.gz")
        expected = (
            proposal["seeds"]
            if history
            else [s for s, r in train.items() if r["wins"] and r["losses"]]
        )
        if (
            result["round"] != len(history)
            or result["proposal"] != proposal
            or read(folder / "proposal.json") != proposal
            or result["model"] != digest(record)
            or result["teacher"] != digest(rows)
            or any(result[k] != v for k, v in trials.teacher_counts(rows).items())
            or result["development"] != digest(pairs)
            or [r["seed"] for r in rows] != expected
            or [r["seed"] for r in pairs] != list(dev)
            or any(r["arms"][0] != dev[r["seed"]]["reference"] for r in pairs)
            or result["dev"] != summarize(pairs)
            or result["reason"] != verdict(result["dev"])
        ):
            raise ValueError("Development artifact mismatch")
        lesson = trials.review(root, history, result)
        if result["incremental_kills"] != lesson["net"] or read(folder / "lesson.json") != lesson:
            raise ValueError("Inconsistent development lesson")
        ref = trials.reuse_source(history, result["model"])
        reuse = {k: result[k] for k in ("reused_from", "extended_from") if k in result}
        if ref is None and reuse:
            raise ValueError("No earlier version of this model")
        if ref:
            earlier = read(trials.directory(root, ref["round"]) / "development.jsonl.gz")
            key = "reused_from" if len(earlier) == len(pairs) else "extended_from"
            if reuse != {key: ref["round"]} or pairs[: len(earlier)] != earlier:
                raise ValueError("Development prefix changed")
        if "stance_coverage" in proposal:
            retained, costs = stances.reusable(root, proposal, record, history)
            if costs != result.get("unchanged_games") or any(
                row != retained.get(row["seed"], row) for row in pairs
            ):
                raise ValueError("Different unchanged development games")
        elif "unchanged_games" in result:
            raise ValueError("Unexpected partial development reuse")
        tasks = [(train[r["seed"]]["source"], r) for r in rows]
        if sum(pool.map(check_teacher, tasks)) != result["labels"]:
            raise ValueError("Different number of comparisons")
        if proposal.get("certify"):
            jobs = [(train[r["seed"]], r) for r in rows]
            count = sum(pool.map(check_certified, jobs))
            if (
                count != proposal["evidence"]["archived_substitutions"]
                or count != result["rechecked"]
            ):
                raise ValueError("Incorrect number of archived interventions")
        evidence.extend(rows)
        endings = []
        if trials.learns_endings(proposal):
            # Evidence only grows. Recreate each contrast once from the
            # source, and check every cumulative file against those results.
            jobs = teacher.ending_jobs(train, evidence[through:])
            verified_endings.extend(pool.map(teacher.ending_pairs, jobs))
            through = len(evidence)
            endings = verified_endings
            if (
                endings != read(folder / "endings.jsonl.gz")
                or result["endings"] != digest(endings)
                or result["ending_pairs"] != sum(len(r["pairs"]) for r in endings)
            ):
                raise ValueError("Different last-decision observations")
        inputs = evidence + endings
        if trials.learns_limits(proposal):
            jobs = limits.jobs(train, evidence, endings)
            verified_limits.extend(pool.map(limits.contrasts, jobs[len(verified_limits) :]))
            if verified_limits != read(folder / "limits.jsonl.gz") or result["limits"] != digest(
                verified_limits
            ):
                raise ValueError("Different public margins in training")
            inputs = limits.attach(evidence, endings, verified_limits)
        elif "limits" in result:
            raise ValueError("Unexpected public margins")
        resampling = None
        source = proposal.get("resample_from")
        if source == len(history):
            inputs, resampling = robustness.assess(
                root, train, source, pool, inputs, proposal, verify=True, reinfer=reinfer
            )
        elif source is not None and not proposal.get("fixed_state_weights"):
            inputs = robustness.inherit(root, source, inputs)
        if result.get("resampling") != resampling:
            raise ValueError("Different training resampling result")
        saved = ValueModel.load(record)
        parent = None
        if history:
            data = read(trials.directory(root, proposal["parent"]) / "model.json")
            parent = ValueModel.load(data)
            policy = data
            if proposal.get("silent_expert"):
                checks = [(train[r["seed"]], r, reinfer) for r in rows]
                if list(pool.map(silent_teacher.verify, checks)) != expected:
                    raise ValueError("Different Silent specialist examples")
                policy = None
            if "contrast" in proposal:
                ref = proposal["contrast"]
                earlier = trials.public_plays(root, ref["rounds"], ref["earlier"])
                first = read(trials.directory(root, ref["earlier"]) / "model.json")
                models = [first, data] if reinfer else None
                jobs = [(train[r["seed"]]["source"], earlier[r["seed"]], r, models) for r in rows]
                if list(pool.map(check_comparison, jobs)) != expected:
                    raise ValueError("Different paired training fights")
            if limit := proposal.get("substitution_limit"):
                previous = trials.prior_probes(root, proposal)
                checks = [(train[r["seed"]], r, limit, reinfer, *previous[r["seed"]]) for r in rows]
                if sum(pool.map(check_sweep, checks)) != result["substitutions"]:
                    raise ValueError("Different number of baseline substitutions")
                policy = None
            intervention_jobs = [
                (train[r["seed"]]["source"], r, policy)
                for r in rows
                if r.get("single") and (reinfer or r["single"]["win"])
            ]
            if intervention_jobs:
                verified = list(pool.map(check_intervention, intervention_jobs))
                print("verified public continuations", len(verified), flush=True)
        forks = None
        if trials.learns_actions(proposal):
            jobs = teacher.action_jobs(train, evidence, proposal)
            forks = list(pool.map(teacher.action_pairs, jobs))
            if forks != read(folder / "actions.jsonl.gz") or result["actions"] != digest(forks):
                raise ValueError("Different public action features")
            if trials.checks_choices(proposal):
                checks = trials.choice_jobs(train, evidence, data, record)
                choices = list(pool.map(teacher.compare_choices, checks))
                if (
                    choices != read(folder / "choices.jsonl.gz")
                    or result["choices"] != digest(choices)
                    or result["choice_stats"] != teacher.choice_stats(choices)
                ):
                    raise ValueError("Different action transfer at the training forks")
        if trials.no_new_examples(proposal, rows, resampling):
            learned, stats = parent, {"unchanged": True, "pairs": 0}
            parent_pairs = read(trials.directory(root, proposal["parent"]) / "development.jsonl.gz")
            if (
                record != data
                or result["training"] != stats
                or result["fit_seconds"] != 0
                or ("reused_from" not in result and "extended_from" not in result)
                or pairs[: len(parent_pairs)] != parent_pairs
            ):
                raise ValueError("Changed a model without new training evidence")
        else:
            split = proposal.get("split_values") and trials.learns_endings(proposal)
            learned, stats = fit(
                evidence if split else inputs,
                character,
                saved.search,
                focus=proposal["focus"],
                penalty=proposal["penalty"],
                parent=parent,
                forks=forks,
                fixed=proposal.get("fixed_state_weights", False),
                middle=trials.specialist(root, proposal),
                partial_rows=endings if split else None,
                study_penalty=proposal.get("study_penalty", False),
                turns=proposal.get("turns", False),
                study_limits=proposal.get("study_limits", False),
                limits=proposal.get("limits", False),
            )
        if (
            not np.allclose(learned.weights, saved.weights, atol=1e-5)
            or (learned.partial is None) != (saved.partial is None)
            or (
                learned.partial is not None
                and not np.allclose(learned.partial, saved.partial, atol=1e-5)
            )
            or stats.get("partial", {}).get("pairs")
            != result["training"].get("partial", {}).get("pairs")
            or stats["pairs"] != result["training"]["pairs"]
            or stats.get("regularization") != result["training"].get("regularization")
            or stats.get("turn_comparison") != result["training"].get("turn_comparison")
            or stats.get("limit_comparison") != result["training"].get("limit_comparison")
            or (learned.limit_weights is None) != (saved.limit_weights is None)
            or (
                learned.limit_weights is not None
                and not np.allclose(learned.limit_weights, saved.limit_weights, atol=1e-5)
            )
            or (learned.turn_weights is None) != (saved.turn_weights is None)
            or (
                learned.turn_weights is not None
                and not np.allclose(learned.turn_weights, saved.turn_weights, atol=1e-5)
            )
            or stats.get("actions", {}).get("pairs")
            != result["training"].get("actions", {}).get("pairs")
            or saved.character != character
            or learned.export().get("middle") != record.get("middle")
            or record["search"] != proposal["search"]
            or learned.actions is not None
            and (
                saved.actions.keys() != learned.actions.keys()
                or not np.allclose(
                    [saved.actions[k] for k in learned.actions],
                    list(learned.actions.values()),
                    atol=1e-5,
                )
            )
        ):
            raise ValueError("Cannot reproduce the trained model")
        if reinfer:
            jobs = [(dev[r["seed"]]["source"], r, [None, record]) for r in pairs]
            if list(pool.map(check_battle, jobs)) != list(dev):
                raise ValueError("Different development comparison")
        else:
            for pair in pairs:
                pending.setdefault(pair["seed"], []).append(pair)
        if not proposal.get("silent_expert"):
            used.update(proposal["seeds"])
        history.append(result)
        if pending and len(history) % 32 == 0:
            replay_history(pool, dev, pending)
        print(
            "checked round",
            result["round"],
            result["labels"],
            "labels",
            len(pairs),
            "pairs",
            flush=True,
        )
    if pending:
        replay_history(pool, dev, pending)
    initial_searches = [(case, reinfer) for case in train.values() if "search" in case]
    if initial_searches:
        successes = sum(pool.map(check_harvest, initial_searches))
        print("verified baseline interventions", successes, "/", len(initial_searches), flush=True)
    if not history:
        raise ValueError("No completed development experiments")
    return history


def verify(root, character, train, dev, workers, *, reinfer=False):
    with battles.executor(workers, character) as pool:
        history = audit_study(pool, root / "study", train, dev, character, reinfer)
        registry = read(root / "registry.json") if (root / "registry.json").is_file() else None
        completed = registry["cycle"] if registry else 0
        pending = (root / "cycles" / f"{completed + 1:03d}" / "selection.json").is_file()
        if completed or pending:
            study = read(root / "study/experiment.json")
            if read(root / "campaign.json") != {
                k: study[k] for k in ("character", "batch", "train", "dev")
            }:
                raise ValueError("Different campaign and study inputs")
        plans = []
        through = 0
        active = None
        for attempt in range(1, completed + int(pending) + 1):
            folder = root / "cycles" / f"{attempt:03d}"
            frozen = read(folder / "selection.json")
            specs = {s: panels.plan(character, s, attempt) for s in ("validation", "final")}
            plans.append(specs)
            selection = release.selection(
                root, history[: frozen["through"]], through, active, attempt, specs
            )
            if selection != frozen:
                raise ValueError("Unexpected candidate selection")
            if (folder / "public-check.json").is_file():
                public_check.verify(root, folder, dev, frozen, reinfer=reinfer)
            if attempt <= completed:
                decision = release.checked_decision(root, folder, attempt, specs, active)
                active, through = decision["active"], decision["through"]
                measured = {s for s in specs if decision[s] != digest(None)}
            else:
                reports = release.checked_reports(folder, frozen)
                measured = {s for s in specs if reports[s] is not None}
                print("verified pending selection", attempt, flush=True)
            forks = folder / "interventions"
            if (forks / "retention.jsonl.gz").is_file():
                rows = interventions.verify(
                    root / "study", train, frozen, forks, inference_pool=pool if reinfer else None
                )
                print("verified training forks", len(rows), flush=True)
            for split in ("development", "validation", "final"):
                dest = folder / "controls" / split
                if not (dest / "report.json").exists():
                    continue
                if split != "development" and split not in measured:
                    raise ValueError("Control present for an unopened panel")
                cases, paired, starts = controls.sources(root, folder, frozen, split, dev)
                pairs, report = controls.check(dest, frozen, cases, paired, starts)
                if read(dest / "report.json") != report:
                    raise ValueError("Different untrained comparison")
                model = frozen["models"][1]
                models = [controls.untrained(model), model] if reinfer else None
                jobs = [(s, r, models) for s, r in zip(cases, pairs, strict=True)]
                checked = list(pool.map(check_battle, jobs))
                print("verified control", attempt, split, len(checked), flush=True)
            for split, spec in specs.items():
                if split not in measured:
                    continue
                cohort = (root if attempt == 1 else folder) / split
                cases, costs = panels.inspect(cohort, spec)
                report = read(folder / split / "report.json")
                if report["cohort"] != costs:
                    raise ValueError("Different Neow starts")
                pairs = read(folder / split / "pairs.jsonl.gz")
                models = frozen["models"] if reinfer else None
                jobs = [(s, r, models) for s, r in zip(cases, pairs, strict=True)]
                checked = list(pool.map(check_battle, jobs))
                print("verified", attempt, split, len(checked), "/", spec["n"], flush=True)
        panels.check_splits(
            character,
            train,
            dev,
            plans,
            additions=cohorts.additions(history),
            extensions=cohorts.extensions(history),
        )
        if registry is not None and registry != {
            "character": character,
            "round": active,
            "model": release.model(root, active),
            "cycle": completed,
            "completed_rounds": through,
        }:
            raise ValueError("Different registered model")
