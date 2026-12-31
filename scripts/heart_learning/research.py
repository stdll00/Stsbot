"""Use development losses and measured costs to choose the next experiment."""

from collections import Counter
from dataclasses import replace

from stsbot.a20.heart_value import Search

from .battles import phase
from .files import digest
from .fit import improves_folds, preferred_penalty

PHASES = ("opening", "middle", "finish")


def leader(history):
    """More Heart kills first. Break ties by the cheaper public policy."""
    # Shorter comparisons preceding a development extension cannot compete
    # with policies assessed on the full set of starts.
    for i in reversed(range(len(history))):
        if "extend_dev" in history[i].get("proposal", {}):
            history = history[i:]
            break
    return max(
        history,
        key=lambda r: (r["dev"]["net"], -r["dev"]["candidate"]["nodes"]),
        default=None,
    )


def learning_parent(history):
    """Do not spend another training budget behind an alarm that never fired.

    The failure alarm is evaluated entirely by Survival before calling the
    learned model. Changing its weights cannot affect these development games.
    Keep the unmodified standings for comparisons and release decisions.
    """
    active = [
        row
        for row in history
        if not (
            row["proposal"]["search"].get("assist") == "failure"
            and row["dev"]["candidate"].get("assist_calls") == 0
        )
    ]
    return leader(active or history)


def diagnose(train):
    losses = Counter()
    solved = Counter()
    forced = Counter()
    for case in train.values():
        stats = case["reference"]["stats"]
        if stats["win"]:
            continue
        area = phase(stats["end_turn"])
        losses[area] += 1
        if case["status"] == "win":
            solved[area] += 1
        if case["status"] == "death":
            forced[area] += 1
    return {
        area: {"losses": losses[area], "winnable": solved[area], "forced": forced[area]}
        for area in PHASES
    }


def verdict(dev):
    if dev["net"] > 0:
        return "development gain only"
    if dev["candidate"]["turn4"] < dev["incumbent"]["turn4"]:
        return "fewer fights survived the first attack cycle"
    if (dev["boss_hp_change"] or 0) > 20:
        return "more Heart HP remained at turn four"
    if dev["lost"] >= dev["gained"] > 0:
        return "regressions offset recovered wins"
    return "no additional Heart kills"


def lesson(comparison, previous, result):
    """Describe measured changes against the strongest earlier alternative."""
    before, after = comparison["incumbent"], comparison["candidate"]
    delta = comparison["net"]
    nodes = after["nodes"] - before["nodes"]
    if "resampling" in result and not result["resampling"]["comparison"]["improves"]:
        outcome = "resampled labels failed the grouped training comparison"
    elif "saturation" in result["proposal"]:
        outcome = "unchanged model on the expanded development cohort"
    elif result["proposal"].get("empty_supply"):
        outcome = "no paired wins or unexplored losses in the training refill"
    elif result.get("reused_from") is not None:
        outcome = "identical policy, reused existing comparison"
    elif delta > 0:
        outcome = "more development kills"
    elif delta == 0 and nodes < 0:
        outcome = "same kill count with less search"
    else:
        outcome = verdict(comparison)
    return {
        "round": result["round"],
        "question": result["proposal"]["question"],
        "against_round": previous,
        "outcome": outcome,
        "gained": comparison["gained"],
        "lost": comparison["lost"],
        "net": delta,
        "turn4_change": after["turn4"] - before["turn4"],
        "common_turn4": comparison["common_turn4"],
        "boss_hp_change": comparison["boss_hp_change"],
        "player_hp_change": comparison["player_hp_change"],
        "loss_change": {
            key: after["losses"].get(key, 0) - before["losses"].get(key, 0) for key in PHASES
        },
        "additional_nodes": nodes,
        "extra_nodes_per_kill": nodes / delta if delta > 0 else None,
        "additional_fights": len(result["proposal"]["seeds"]),
        "new_state_pairs": result["new_pairs"],
        "single_changes": result["single_changes"],
    }


def controlled(history):
    """Re-use public state weights to isolate a change in decision making."""
    best = learning_parent(history)
    if not best:
        return None
    if len(history) == 6:
        # Broaden the cheapest promising sampler. Do not multiply the most
        # expensive existing budget by increasing both width and samples.
        improved = [
            r for r in history if r["dev"]["net"] > 0 and r["proposal"]["search"]["samples"] >= 5
        ]
        parent = min(improved, key=lambda r: r["dev"]["candidate"]["nodes"], default=best)
        question = "Do diverse future hands and one more turn convert more wins?"
        search = Search(
            width=24, samples=5, depth=14, horizon=3, blend=0.5, pressure=0.3, spread=True
        )
    elif len(history) == 7:
        parent = best
        question = "Can a learned action preference improve the leader at the same search budget?"
        search = replace(Search(**best["proposal"]["search"]), advice=32.0)
    elif len(history) == 8 and best["proposal"]["search"].get("spread"):
        parent = best
        question = "Can fewer shuffles preserve the gains from diverse hands at lower cost?"
        search = replace(Search(**best["proposal"]["search"]), samples=3)
    else:
        return None
    return {
        "question": question,
        "parent": parent["round"],
        "fixed_state_weights": True,
        "focus": None,
        "search": search.export(),
        "penalty": 1.0,
        "seeds": [],
    }


def confirmed_preference(train, history, batch):
    """If imitating all forks stalls, test only verified one-move rescues."""
    if len(history) < 12 or any(r["proposal"].get("confirm") for r in history):
        return None
    actions = [r for r in history if r["proposal"]["search"].get("advice")]
    certified = sum(r["single_changes"] for r in history)
    certified += sum(
        bool((case.get("search", {}).get("single") or {}).get("win")) for case in train.values()
    )
    if not actions or max(r["incremental_kills"] for r in actions) > 0 or certified < 6:
        return None
    best = learning_parent(history)
    # A known witness alone is not evidence that its first differing action is
    # effective. Recheck it with the current leader, skipping its prior probes.
    tested = {
        s
        for r in history
        if r["proposal"].get("parent") == best["round"]
        for s in r["proposal"]["seeds"]
    }
    possible = [
        s
        for s, c in train.items()
        if c["wins"] and not c["reference"]["stats"]["win"] and s not in tested
    ]
    selected = sorted(possible, key=lambda s: digest(["confirm", s]))[:batch]
    search = replace(Search(**best["proposal"]["search"]), advice=48.0)
    return {
        "question": "Do preferences supported by a single successful substitution improve play?",
        "evidence": {
            "prior_single_wins": certified,
            "best_action_gain": max(r["incremental_kills"] for r in actions),
        },
        "confirm": True,
        "verified_actions": True,
        "fixed_state_weights": True,
        "focus": None,
        "parent": best["round"],
        "search": search.export(),
        "penalty": 0.5,
        "seeds": selected,
    }


def inherited(proposal):
    return {
        name: proposal[name]
        for name in (
            "endings",
            "verified_actions",
            "split_values",
            "turns",
            "limits",
            "resample_from",
        )
        if proposal.get(name)
    }


def split_source(history, character):
    """Revisit the first mixed fit only after subsequent comparisons have stalled."""
    if character != "watcher" or not history or history[-1]["incremental_kills"] > 0:
        return None
    if any(r["proposal"].get("split_values") for r in history):
        return None
    source = next((r for r in history if r.get("ending_pairs")), None)
    if not source or len(history) < source["round"] + 4:
        return None
    best = leader(history)["proposal"]
    if best.get("middle_round") is not None or best["search"].get("advice"):
        return None
    return source


def separate_targets(history, source, comparison):
    if not comparison:
        return None
    for name in ("starts", "endings"):
        task = comparison[name]
        if task["separate"]["loss"] >= task["pooled"]["loss"]:
            return None
    parent = leader(history)
    return {
        "question": "Do separate weights for unfinished turns and turn boundaries improve kills?",
        "parent": parent["round"],
        "evidence": {"source": source["round"], **comparison},
        "endings": True,
        "split_values": True,
        "focus": None,
        "search": parent["proposal"]["search"],
        "penalty": 1.0,
        "seeds": [],
    }


def public_pair(history, character):
    """Find a state-evaluation change with the same public search settings."""
    if character != "watcher" or any("contrast" in r["proposal"] for r in history):
        return None
    newer = next((r for r in history if r.get("ending_pairs")), None)
    # First allow five follow-ups on the new targets and decision rules.
    if not newer or len(history) < newer["round"] + 6 or newer["incremental_kills"] <= 0:
        return None
    proposal = newer["proposal"]
    prior = history[proposal["parent"]]
    if (
        prior["proposal"]["search"] != proposal["search"]
        or proposal["search"].get("advice")
        or "middle_round" in proposal
    ):
        return None
    return prior, newer


def public_comparison(prior, newer, comparison, rounds, seeds):
    """Opposing changes in development justify new *training* comparisons."""
    if min(comparison["gained"], comparison["lost"]) < 5 or not seeds:
        return None
    base = newer["proposal"]
    return {
        "question": "Can comparing public training wins in both directions recover lost wins?",
        "parent": newer["round"],
        "contrast": {"earlier": prior["round"], "rounds": rounds},
        "evidence": {
            "development_gained": comparison["gained"],
            "development_lost": comparison["lost"],
            "cached_training_plays": len(seeds),
        },
        "seeds": seeds,
        "focus": base["focus"],
        "search": base["search"],
        "penalty": base["penalty"],
        **inherited(base),
    }


def middle_policy(history):
    """Try a specialist only when better middle survival cost wins in the opening."""
    if len(history) < 12 or any("middle_round" in r["proposal"] for r in history):
        return None
    best = leader(history)
    champion = best["dev"]["candidate"]
    reached = champion["turn4"]
    if not reached:
        return None
    losses = champion["losses"].get("middle", 0)
    options = []
    for result in history:
        arm = result["dev"]["candidate"]
        # A smaller absolute number of deaths can just mean fewer entrants.
        at_risk = arm["turn4"]
        if not 0 < at_risk < reached or result["dev"]["net"] <= 0:
            continue
        missed = arm["losses"].get("middle", 0)
        if missed * reached < losses * at_risk:
            options.append(result)
    if not options:
        return None

    def rank(result):
        arm = result["dev"]["candidate"]
        return arm["losses"].get("middle", 0) / arm["turn4"], -arm["kills"], arm["nodes"]

    other = min(options, key=rank)
    alternative = other["dev"]["candidate"]
    return {
        "question": "Can a middle-turn specialist preserve the leader's opening and finish?",
        "evidence": {
            "leader": {"turn4": reached, "middle_deaths": losses},
            "specialist": {
                "turn4": alternative["turn4"],
                "middle_deaths": alternative["losses"].get("middle", 0),
            },
        },
        "parent": best["round"],
        "middle_round": other["round"],
        **inherited(best["proposal"]),
        "fixed_state_weights": True,
        "focus": None,
        "search": best["proposal"]["search"],
        "penalty": 1.0,
        "seeds": [],
    }


def closing_states(history):
    """Fill in missing training signals when a fight ends before the next turn."""
    if len(history) < 12 or any(r["proposal"].get("endings") for r in history):
        return None
    best = learning_parent(history)
    losses = best["dev"]["candidate"]["losses"]
    short = losses.get("opening", 0) + losses.get("middle", 0)
    if short * 2 <= sum(losses.values()) or history[-1]["incremental_kills"] > 0:
        return None
    return {
        "question": "Do last decisions on losing turns complement the turn-start labels?",
        "evidence": {"deaths_through_turn_6": short, "total_losses": sum(losses.values())},
        "parent": best["round"],
        **inherited(best["proposal"]),
        "endings": True,
        "focus": None,
        "search": best["proposal"]["search"],
        "penalty": 1.0,
        "seeds": [],
    }


def restrict_actions(history):
    """Test narrower generalization if learning the handoffs lost development wins."""
    prior = next((r for r in history if r["proposal"].get("confirm")), None)
    if (
        prior is None
        or prior["incremental_kills"] >= 0
        or history[-1]["incremental_kills"] > 0
        or any(r["proposal"]["search"].get("matched") for r in history)
    ):
        return None
    transfer = prior["choice_stats"]
    before = transfer["parent"]["took_alternative"]
    after = transfer["candidate"]["took_alternative"]
    if after <= before:
        return None
    original = prior["proposal"]
    return {
        "question": "Does restricting learned choices to verified action pairs retain more wins?",
        "evidence": {
            "round": prior["round"],
            "took_alternative": [before, after],
            "development_change": prior["incremental_kills"],
        },
        "parent": original["parent"],
        "verified_actions": True,
        "fixed_state_weights": True,
        "focus": None,
        "search": replace(Search(**original["search"]), matched=True).export(),
        "penalty": original["penalty"],
        "seeds": [],
    }


def reserve_openings(train, history):
    """If advice did not transfer, use it to decide what deserves further search."""
    if not any(r["proposal"].get("split_values") for r in history):
        return None
    if any(r["proposal"].get("certify") for r in history):
        return None
    prior = next((r for r in history if r["proposal"]["search"].get("matched")), None)
    if not prior or prior["incremental_kills"] > 0:
        return None
    choices = prior["choice_stats"]
    preferred = choices["candidate"]["preferred_alternative"]
    taken = choices["candidate"]["took_alternative"]
    if taken >= preferred:
        return None
    parent = leader(history)
    original = parent["proposal"]
    if original["search"].get("advice") or "middle_round" in original:
        return None
    catalog = {
        seed: sum(name.startswith("step-") for name in case["wins"]) for seed, case in train.items()
    }
    seeds = [s for s, n in catalog.items() if n]
    if not seeds:
        return None
    return {
        "question": "Can learned preferences keep useful openings in search without overriding the final choice?",
        "evidence": {
            "round": prior["round"],
            "preferred": preferred,
            "taken": taken,
            "development_change": prior["incremental_kills"],
            "archived_substitutions": sum(catalog.values()),
        },
        **inherited(original),
        "certify": True,
        "verified_actions": True,
        "fixed_state_weights": True,
        "parent": parent["round"],
        "focus": None,
        "search": replace(Search(**original["search"]), advice=32.0, reserve=True).export(),
        "penalty": 1.0,
        "seeds": seeds,
    }


def regularization_trial(history):
    """Reprice certified paths with the same search, then change only regularization."""
    latest = history[-1]
    prior = latest["proposal"]
    if prior.get("study_penalty"):
        comparison = latest["training"]["regularization"]
        options = comparison["choices"]
        control = next(row for row in options if row["penalty"] == prior["penalty"])
        best = preferred_penalty(options, prior["penalty"])
        if best == control:
            return None
        return {
            "question": "Does better ranking on every training fold improve public Heart kills?",
            "evidence": {"fights": comparison["fights"], "before": control, "after": best},
            "parent": latest["round"],
            "focus": None,
            "endings": True,
            "search": prior["search"],
            "penalty": best["penalty"],
            "seeds": [],
        }
    if not prior.get("certify") or not latest.get("new_pairs"):
        return None
    parent = leader(
        [
            r
            for r in history
            if r["proposal"].get("endings")
            and not r["proposal"].get("split_values")
            and not r["proposal"]["search"].get("advice")
            and "middle_round" not in r["proposal"]
        ]
    )
    # A search-only leader inherited the weights and has no fit count of its own.
    if not parent or max(r.get("training", {}).get("fights", 0) for r in history) < 5:
        return None
    return {
        "question": "Do the newly certified paths improve the public state evaluation?",
        "evidence": {"verified": latest["rechecked"], "pairs": latest["new_pairs"]},
        "parent": parent["round"],
        "focus": None,
        "endings": True,
        "study_penalty": True,
        "search": parent["proposal"]["search"],
        "penalty": 1.0,
        "seeds": [],
    }


def turn_trial(history):
    """Test turn effects once, against the matched constant-weight fit."""
    if not history or any(r["proposal"].get("turns") for r in history):
        return None
    # The stance-only trial changes the search budget, not the training rows.
    recent = history[:-1] if "stance_coverage" in history[-1]["proposal"] else history
    if not recent:
        return None
    parent = recent[-1]
    source = next((r for r in reversed(recent[-2:]) if r["proposal"].get("study_penalty")), None)
    if source is None:
        return None
    comparison = source["training"].get("turn_comparison")
    if not comparison or not improves_folds(comparison["before"], comparison["after"]):
        return None
    prior = parent["proposal"]
    if (
        prior["penalty"] != comparison["before"]["penalty"]
        or prior["search"] != source["proposal"]["search"]
        or prior["seeds"]
        or prior["focus"] is not None
        or not prior.get("endings")
    ):
        return None
    return {
        "question": "Can the same state features improve Heart kills when their weights vary with the public turn?",
        "parent": parent["round"],
        "focus": None,
        "endings": True,
        "turns": True,
        "study_limits": True,
        "evidence": {"source": source["round"], **comparison},
        "penalty": prior["penalty"],
        "search": prior["search"],
        "seeds": [],
    }


def limit_trial(history):
    """Ask for a public trial only if both kinds of training labels benefit."""
    if not history or not history[-1]["proposal"].get("study_limits"):
        return None
    parent = history[-1]
    comparison = parent["training"]["limit_comparison"]
    before, after = comparison["before"], comparison["after"]
    if not improves_folds(before, after) or any(
        after[name] >= before[name] for name in ("starts", "endings")
    ):
        return None
    return {
        "question": "Can visible damage limits and survival margins improve Heart kills?",
        "parent": parent["round"],
        "focus": None,
        "endings": True,
        "turns": True,
        "limits": True,
        "evidence": comparison,
        "penalty": parent["proposal"]["penalty"],
        "search": parent["proposal"]["search"],
        "seeds": [],
    }


def resampling_trial(history):
    """Test draw dependence once after the turn and public margin comparisons."""
    if (
        not history
        or not any(history[-1]["proposal"].get(k) for k in ("limits", "study_limits"))
        or any("resample_from" in r["proposal"] for r in history)
    ):
        return None
    parent = learning_parent(history)
    prior = parent["proposal"]
    if not prior.get("turns") or prior.get("focus") or prior["search"].get("advice"):
        return None
    edits = sum(r.get("single_changes", 0) + r.get("rechecked", 0) for r in history)
    if edits < 5 or not any(r.get("rechecked") for r in history):
        return None
    return {
        "question": "Do single-action wins under resampled hidden draws transfer to other fights?",
        "parent": parent["round"],
        "focus": None,
        **inherited(prior),
        "resample_from": len(history),
        "evidence": {"recorded_rescues": edits},
        "penalty": prior["penalty"],
        "search": prior["search"],
        "seeds": [],
    }


def training_rescues(train):
    for case in train.values():
        search = case.get("search", {})
        if (search.get("single") or {}).get("win"):
            yield next(label for label in search["labels"] if label["from"] == "recorded")


def preserve_survival(train, history):
    """Narrow Ironclad overrides, but reconsider an alarm that never fired."""
    if not history or history[0]["dev"]["net"] >= 0:
        return None
    previous = history[-1]
    before = previous["proposal"]["search"]
    evidence = {}
    if len(history) == 1:
        mode = "risk"
        question = "Can searching only at Survival warnings keep more Ironclad wins?"
    elif len(history) == 2 and before.get("assist") == "risk" and previous["dev"]["lost"]:
        mode = "failure"
        question = "Can restricting overrides to predicted immediate losses avoid regressions?"
    elif (
        len(history) == 3
        and before.get("assist") == "failure"
        and previous["dev"]["candidate"].get("assist_calls") == 0
        and history[0]["dev"]["gained"]
    ):
        # Only count one intervention per training fight. A late failure may
        # have become avoidable long before Survival could see a lethal move.
        turns = Counter(label["turn"] for label in training_rescues(train))
        if sum(turns.values()) < 6 or turns[1] < max(2, max(turns.values())):
            return None
        evidence = {
            "first_turn_rescues": turns[1],
            "training_rescues": sum(turns.values()),
            "assist_calls": previous["dev"]["candidate"]["assist_calls"],
            "unrestricted_gains": history[0]["dev"]["gained"],
        }
        mode = "opening"
        question = "Can first-turn search prevent losses before Survival raises a warning?"
    elif (
        len(history) == 4
        and before.get("assist") == "opening"
        and previous["dev"]["lost"] >= previous["dev"]["gained"] > 0
    ):
        steps = [r["step"] for r in training_rescues(train) if r["turn"] == 1]
        calls = previous["dev"]["candidate"]["assist_calls"]
        if not steps or max(steps) > 2 or calls <= 2 * previous["dev"]["entrances"]:
            return None
        evidence = {"training_steps": sorted(steps), "assist_calls": calls}
        mode = "first_cards"
        question = "Can handing back after two opening cards keep the recovered wins?"
    elif (
        len(history) == 5
        and before.get("assist") == "first_cards"
        and previous["dev"]["gained"] == previous["dev"]["lost"] > 0
        and previous["dev"]["lost"] < history[-2]["dev"]["lost"]
    ):
        evidence = {
            "previous_losses": history[-2]["dev"]["lost"],
            "assist_calls": previous["dev"]["candidate"]["assist_calls"],
        }
        mode = "preserve"
        question = "Can keeping the original opening when any public line survives prevent losses?"
    else:
        return None
    return {
        "question": question,
        "evidence": {
            "gained": previous["dev"]["gained"],
            "lost": previous["dev"]["lost"],
            "nodes": previous["dev"]["candidate"]["nodes"],
            **evidence,
        },
        "parent": previous["round"],
        "fixed_state_weights": True,
        "focus": None,
        "search": replace(Search(**before), assist=mode).export(),
        "penalty": 1.0,
        "seeds": [],
    }


def warning_target(history, character):
    """When narrowing action advice stalls, inspect where the leader still dies."""
    if (
        character != "watcher"
        or not history
        or not history[-1]["proposal"]["search"].get("matched")
        or history[-1]["incremental_kills"] > 0
        or any(r["proposal"]["search"].get("wrath_width") for r in history)
    ):
        return None
    parent = leader(history)
    # Isolate the change in width from action relearning and phase switching.
    proposal = parent["proposal"]
    if proposal["search"].get("advice") or "middle_round" in proposal:
        return None
    return parent


def widen_on_warning(parent, observations):
    """Only spend extra nodes on a minority of calls associated with most losses."""
    losses = wins = lost_at_warning = won_at_warning = calls = warnings = 0
    for won, total, exposed, last in observations:
        calls += total
        warnings += exposed
        if won:
            wins += 1
            won_at_warning += int(last)
        else:
            losses += 1
            lost_at_warning += int(last)
    if (
        lost_at_warning * 2 <= losses
        or warnings * 2 >= calls
        or (wins and lost_at_warning * wins <= won_at_warning * losses)
    ):
        return None
    proposal = parent["proposal"]
    search = Search(**proposal["search"])
    return {
        "question": "Does extra search during visibly lethal Wrath attacks recover more wins?",
        "parent": parent["round"],
        "evidence": {
            "losses": losses,
            "wins": wins,
            "last_warning_in_losses": lost_at_warning,
            "last_warning_in_wins": won_at_warning,
            "calls": calls,
            "warnings": warnings,
        },
        **inherited(proposal),
        "fixed_state_weights": True,
        "focus": None,
        "search": replace(search, wrath_width=search.width * 2).export(),
        "penalty": proposal["penalty"],
        "seeds": [],
    }


def substitution_seeds(train, batch, *, tested=()):
    """Use the furthest surviving losses when positive fights are very sparse."""
    eligible = [
        seed
        for seed, case in train.items()
        if seed not in tested
        and not case["reference"]["stats"]["win"]
        and case["status"] != "death"
        and case["reference"]["stats"]["end_turn"] >= 5
        and not (case.get("search", {}).get("single") or {}).get("win")
    ]

    def priority(seed):
        case = train[seed]
        return bool(case["wins"]), -case["reference"]["stats"]["end_turn"], digest(["fork", seed])

    return sorted(eligible, key=priority)[: min(8, batch)]


def sparse_recovery(train, history, batch, character):
    """If broad branching found little, vary a single late move under the baseline."""
    if character not in ("silent", "defect") or len(history) < 3:
        return None
    previous = [r["proposal"] for r in history if r["proposal"].get("substitution_limit")]
    if previous and not any("supply" in r["proposal"] for r in history):
        return None
    matched = sum(bool(c["wins"] and c["losses"]) for c in train.values())
    if matched >= 8 or sum(r["single_changes"] for r in history) >= 6:
        return None
    tested = {s for proposal in previous for s in proposal["seeds"]}
    seeds = substitution_seeds(train, batch, tested=tested)
    if not seeds:
        return None
    parent = leader(history)
    original = parent["proposal"]
    if previous:
        # Only the new training evidence changes. Preserve the search budget
        # and avoid rerunning the first cohort's intervention experiments.
        return {
            "question": "Do untested late substitutions add wins after a training refill?",
            "evidence": {"earlier_sweeps": len(tested), "paired_fights": matched},
            "parent": parent["round"],
            "fresh_sweep": True,
            "substitution_limit": previous[0]["substitution_limit"],
            "seeds": seeds,
            "focus": original["focus"],
            "search": original["search"],
            "penalty": original["penalty"],
            **inherited(original),
        }
    search = Search(**original["search"])
    return {
        "question": "Can one-move rescues and a broader range of hands improve sparse training?",
        "evidence": {
            "initial_paired_fights": matched,
            "earlier_discoveries": sum(r["discoveries"] for r in history),
            "failed_baseline_searches": sum(
                bool(case.get("search") and not case["wins"]) for case in train.values()
            ),
        },
        "parent": parent["round"],
        "substitution_limit": 96,
        "seeds": seeds,
        "focus": None,
        "search": replace(search, width=max(18, search.width), spread=True, advice=24.0).export(),
        "penalty": 1.0,
    }


def extend_survivors(parent, extended):
    """One more intervention is a new hypothesis only after observed extra turns."""
    proposal = parent["proposal"]
    if not extended or "follow_round" in proposal:
        return None
    return {
        "question": "Can another change convert the longer baseline continuations into kills?",
        "evidence": {"extended_losses": extended},
        "parent": parent["round"],
        "follow_round": parent["round"],
        "substitution_limit": proposal["substitution_limit"],
        "seeds": list(extended),
        "focus": proposal["focus"],
        "search": proposal["search"],
        "penalty": proposal["penalty"],
        **inherited(proposal),
    }


def stalled_search(history, parent, area, search):
    """Separate collecting more labels from repeating an unsuccessful search change."""
    trials = [
        row
        for row in history
        if "priorities" in row["proposal"]
        and row["proposal"]["focus"] == area
        and "discovery_phase" not in row["proposal"]
    ][-3:]
    if len(trials) < 3 or "middle_round" in parent:
        return None

    def changes(before, after):
        return {
            key: [before.get(key), after.get(key)]
            for key in sorted(before.keys() | after.keys())
            if before.get(key) != after.get(key)
        }

    delta = changes(parent["search"], search)
    if not delta:
        return None
    for row in trials:
        p = row["proposal"]
        previous = history[p["parent"]]["proposal"]["search"]
        if (
            row["incremental_kills"] >= 0
            or not row["discoveries"]
            or changes(previous, p["search"]) != delta
        ):
            return None
    return {
        "search_change": delta,
        "rounds": [row["round"] for row in trials],
        "development_deltas": [row["incremental_kills"] for row in trials],
        "discoveries": sum(row["discoveries"] for row in trials),
    }


def propose(train, history, used, batch, *, character="watcher"):
    """Prioritize recoverable losses. Never read validation/final cases here."""
    if not history:
        return {
            "question": "Can recorded wins improve the ranking of public combat states?",
            "focus": None,
            "search": Search().export(),
            "penalty": 1.0,
            "seeds": [],
        }
    comparison = (
        (preserve_survival(train, history) if character == "ironclad" else None)
        or sparse_recovery(train, history, batch, character)
        or controlled(history)
        or confirmed_preference(train, history, batch)
        or middle_policy(history)
        or closing_states(history)
        or restrict_actions(history)
        or (reserve_openings(train, history) if character == "watcher" else None)
        or (regularization_trial(history) if character == "watcher" else None)
        or (turn_trial(history) if character == "watcher" else None)
        or (limit_trial(history) if character == "watcher" else None)
        or (resampling_trial(history) if character == "watcher" else None)
    )
    if comparison:
        if character == "ironclad":
            parent = history[comparison["parent"]]
            assist = parent["proposal"]["search"].get("assist")
            if assist and "assist" not in comparison["search"]:
                comparison["search"] = dict(comparison["search"], assist=assist)
        return comparison
    best = learning_parent(history)
    dev = best["dev"]
    diag = diagnose(train)
    available = {key: [] for key in PHASES}
    for seed, case in train.items():
        stats = case["reference"]["stats"]
        if seed not in used and not stats["win"] and case["status"] != "death":
            available[phase(stats["end_turn"])].append(seed)

    def previous_trials(area):
        return [
            r
            for r in history
            if r["proposal"].get("discovery_phase", r["proposal"]["focus"]) == area
        ]

    priorities = {}
    for area in PHASES:
        if not available[area]:
            continue
        counts = diag[area]
        # Laplace smoothing gives unconfirmed fights some exploration budget.
        opportunity = (counts["winnable"] + 1) / (counts["losses"] - counts["forced"] + 2)
        misses = dev["candidate"]["losses"].get(area, 0)
        priority = (misses + 1) * opportunity
        if area == "middle" and (dev["boss_hp_change"] or 0) > 20:
            priority *= 2
        if area == "opening" and dev["candidate"]["turn4"] < dev["incumbent"]["turn4"]:
            priority *= 2
        previous = previous_trials(area)
        for r in previous:
            cost = r["dev"]["candidate"]["nodes"] / max(1, r["dev"]["incumbent"]["nodes"])
            gain = max(0, r["incremental_kills"])
            # Expand productive directions, discount expensive null results.
            priority *= (1 + min(gain, 5) / 5) / (1 + min(4, cost) / (1 + gain))
        priorities[area] = round(priority, 6)
    if not priorities:
        return None
    area = max(priorities, key=priorities.get)
    previous = previous_trials(area)
    count = len(previous)
    # Change one source of uncertainty first. Further attempts need different
    # entrances and a larger sample, longer horizon or different regularization.
    question, search, back = {
        "opening": (
            "Will more public shuffles avoid early lethal lines?",
            Search(samples=5 + 2 * min(3, count), blend=0.5, pressure=0.25),
            2,
        ),
        "middle": (
            "Can an earlier damage race convert survivors into kills?",
            Search(pressure=min(1.5, 0.65 + 0.25 * count), blend=0.5, horizon=2 + min(count, 2)),
            1,
        ),
        "finish": (
            "Does planning through the next attack cycle close late fights?",
            Search(horizon=min(5, 3 + count), blend=0.5, pressure=0.4, depth=16),
            2,
        ),
    }[area]
    if len(history) >= 9 and best["proposal"]["search"].get("spread"):
        # After the controlled comparisons, preserve a successful search strategy
        # and change only the budget associated with the chosen failure phase.
        base = Search(**best["proposal"]["search"])
        if area == "opening":
            search = replace(base, samples=min(7, base.samples + 2))
        elif area == "middle":
            search = replace(base, pressure=min(1.5, base.pressure + 0.2))
        else:
            search = replace(base, horizon=min(5, base.horizon + 1), depth=max(16, base.depth))
    if best["proposal"]["search"].get("assist"):
        search = replace(search, assist=best["proposal"]["search"]["assist"])
    multiplier = 1.0
    if previous:
        last = previous[-1]
        efficiency = last["discoveries"] / max(1, last["search_seconds"])
        multiplier = 1.5 if last["incremental_kills"] > 0 and efficiency >= 0.02 else 0.5
    limit = max(1, round(batch * multiplier))
    # Do not rank by seed value or by the discovered winner of a dev battle.
    seeds = sorted(available[area], key=lambda s: digest(["train", s]))[:limit]
    proposal = {
        "question": question,
        "focus": area,
        **inherited(best["proposal"]),
        "priorities": priorities,
        "parent": best["round"],
        "search": search.export(),
        "penalty": 3.0 if count % 2 == 0 else 1.0,
        "back": back,
        "width": 48 if multiplier < 1 else 72 if multiplier == 1 else 96,
        "seeds": seeds,
    }
    base = best["proposal"]
    if character == "watcher" and (
        stalled := stalled_search(history, base, area, proposal["search"])
    ):
        proposal.update(
            question="Can new counterfactuals help with the leader's search and fit settings?",
            discovery_phase=area,
            evidence=stalled,
            focus=base["focus"],
            search=base["search"],
            penalty=base["penalty"],
        )
    return proposal
