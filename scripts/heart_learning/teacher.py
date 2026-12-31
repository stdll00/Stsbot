"""Retrospective counterfactuals. Nothing in this module is called by a player."""

import time

import numpy as np

from scripts.verify_watcher_lines import replay
from scripts.watcher_misses import first_difference
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.heart_action import move_features, preference
from stsbot.a20.heart_value import (
    PRIOR,
    TABLES,
    HeartPlayer,
    LearnedBeam,
    Search,
    ValueModel,
    features,
)
from stsbot.a20.review import describe, restore, snapshot

from . import battles


def branch(entry, moves, step):
    state = entry.copy()
    for action in moves[:step]:
        if state.step(action):
            raise ValueError("Terminal prefix in training data")
    return state


def inspect_line(entry, moves, won, *, last=False, limits=False):
    """Keep the first or last public decision of each turn, before playing its action."""
    game = battles.battles.game
    if bool(replay(game, entry, moves, "teacher")[0]) != won:
        raise ValueError("Teacher label disagrees with terminal replay")
    state = entry.copy()
    turns = {}
    for i, action in enumerate(moves):
        obs = state.observation()
        s = obs["scalars"][0]
        if s[3] != 56:
            raise ValueError("Invalid training observation")
        turn = int(s[9])
        if last or turn not in turns:
            turns[turn] = i, None if s[31] else {key: obs[key].copy() for key in TABLES}
        if bool(state.step(action)) != (i + 1 == len(moves)):
            raise ValueError("Unexpected terminal step")
    complete = [row for _, row in turns.values() if row is not None]
    encoded = iter(())
    if complete:
        raw = {key: np.concatenate([row[key] for row in complete]) for key in TABLES}
        encoded = iter(features(raw, limits=limits))
    return {t: (i, next(encoded) if row is not None else None) for t, (i, row) in turns.items()}


def labels(entry, won, lost, *, endings=False, limits=False):
    """Compare states of opposite outcomes at *the same turn of the same fight*."""
    positives = [
        (name, path, inspect_line(entry, path, True, last=endings, limits=limits))
        for name, path in won.items()
    ]
    negatives = [
        (path, inspect_line(entry, path, False, last=endings, limits=limits)) for path in lost
    ]
    labels = []
    pairs = []
    for name, win, a in positives:
        for loss, b in negatives:
            i = first_difference(win, loss)
            obs = {k: v[0] for k, v in branch(entry, loss, i).observation().items()}
            if obs["scalars"][31]:
                continue
            labels.append(
                {
                    "from": name,
                    "step": i + 1,
                    "turn": int(obs["scalars"][9]),
                    "prior": describe(obs, loss[i]),
                    "alternative": describe(obs, win[i]),
                    "actions": [loss[i], win[i]],
                }
            )
            # A branch that loses before another turn produces no later turn
            # starts. Contrast the last decisions on its losing turn instead.
            shared = a.keys() & b.keys()
            for t in sorted(shared & {max(b)} if endings else shared):
                if a[t][0] > i and b[t][0] > i and a[t][1] is not None and b[t][1] is not None:
                    delta = a[t][1] - b[t][1]
                    # Keep the same contrasts for both representations.
                    if delta[: len(PRIOR)].any():
                        pairs.append((t, delta))
    return labels, pairs


def ending_pairs(job):
    from .fit import encode

    source, row = job
    if row["seed"] != source["seed"]:
        raise ValueError("Mismatched ending source")
    entry, _ = battles.battles.entrance(source)
    _, pairs = labels(entry, row["wins"], row["losses"], endings=True)
    return encode(({"seed": row["seed"]}, pairs))


def ending_jobs(train, evidence):
    return [(train[r["seed"]]["source"], r) for r in evidence if r["labels"]]


def action_examples(job):
    """Recreate the common prefix. Both choices must be legal on that same screen."""
    source, row = job
    if row["seed"] != source["seed"]:
        raise ValueError("Mismatched intervention source")
    if row["labels"]:
        entry, _ = battles.battles.entrance(source)
        for label in row["labels"]:
            path = row["wins"][label["from"]]
            i = label["step"] - 1
            loss, win = label["actions"]
            if (
                i < 0
                or path[i] != win
                or not any(
                    line[:i] == path[:i] and line[i] == loss
                    for line in row["losses"]
                    if len(line) > i
                )
            ):
                raise ValueError("Unmatched fork")
            state = branch(entry, path, i)
            obs = {k: v[0] for k, v in state.observation().items()}
            delta = move_features(obs, win)
            for feature, value in move_features(obs, loss).items():
                delta[feature] = delta.get(feature, 0.0) - value
            if any(delta.values()):
                yield label, state, {k: v for k, v in delta.items() if v}


def action_pairs(job):
    pairs = [[label["turn"], delta] for label, _, delta in action_examples(job)]
    return {"seed": job[1]["seed"], "pairs": pairs}


def origin(case, row):
    """An archive row can come from the cohort's first baseline counterfactual."""
    if row.get("method") == "archive" and case.get("search"):
        return case["search"]
    return row


def action_jobs(train, evidence, proposal):
    """Each successful intervention contributes one contrast, regardless of other wins."""
    jobs = []
    for row in evidence:
        if proposal.get("verified_actions"):
            row = origin(train[row["seed"]], row)
            if row.get("method") == "archived substitutions":
                for label in row["labels"]:
                    moves = row["wins"][label["from"]]
                    single = {"step": label["step"], "win": True, "moves": moves}
                    jobs.append(
                        (train[row["seed"]]["source"], dict(row, labels=[label], single=single))
                    )
                continue
            if not row.get("single") or not row["single"]["win"]:
                continue
            first = next(item for item in row["labels"] if item["from"] == "recorded")
            if first["step"] != row["single"]["step"]:
                raise ValueError("Wrong verified action")
            row = dict(row, labels=[first])
        jobs.append((train[row["seed"]]["source"], row))
    return jobs


class ForkCoverage(LearnedBeam):
    """Observe which public samples scored the alternative without changing pruning."""

    def __init__(self, game, model, alternative):
        super().__init__(game, model)
        self.alternative = alternative
        self.completed = set()
        self.survived = set()

    def _record(self, best, samples, first, scores, finished, dead):
        matched = finished & (first == self.alternative)
        self.completed.update(samples[matched])
        self.survived.update(samples[matched & ~dead])
        super()._record(best, samples, first, scores, finished, dead)


def compare_choices(job):
    """Measure action transfer at a forced training prefix, separately from live wins."""
    source, row, parent, candidate = job
    (label,) = row["labels"]
    step = label["step"] - 1
    prior, alternative = label["actions"]
    loss = row["losses"][0]
    if (
        row["seed"] != source["seed"]
        or not row["single"]["win"]
        or loss[step] != prior
        or row["single"]["moves"][: step + 1] != [*loss[:step], alternative]
    ):
        raise ValueError("Expected a verified substitution")
    player = battles.battles
    entry, _ = player.entrance(source)
    state = branch(entry, loss, step)
    coverage = candidate["search"].get("reserve")
    arms = []
    for record in (parent, candidate):
        restore(player.game, state)
        obs = snapshot(player.game)
        model = ValueModel.load(record)
        policy = HeartPlayer(player.game, player.base, model)
        turn = int(obs["scalars"][player.s["turn"]])
        active = model.for_turn(turn)
        if coverage:
            policy.beam = ForkCoverage(player.game, active, alternative)
        action = policy(obs, int(obs["scalars"][player.s["decision_kind"]]))
        if not obs["mask"][action] or player.game.env.pool_live:
            raise ValueError("Invalid public choice at the training fork")
        weights = active.actions or {}
        gap = preference(obs, alternative, weights) - preference(obs, prior, weights)
        arms.append(
            {
                "action": int(action),
                "choice": describe(obs, action),
                "took_alternative": action == alternative,
                "preference_gap": round(float(gap), 9),
                "nodes": policy.nodes,
                **(
                    {
                        "completed_samples": len(policy.beam.completed),
                        "surviving_samples": len(policy.beam.survived),
                    }
                    if coverage
                    else {}
                ),
            }
        )
    return {"seed": row["seed"], "label": label, "arms": arms}


def choice_stats(rows):
    """A higher learned score need not change the move selected after public search."""
    return {
        "examples": len(rows),
        **{
            name: {
                "preferred_alternative": sum(r["arms"][i]["preference_gap"] > 0 for r in rows),
                "took_alternative": sum(r["arms"][i]["took_alternative"] for r in rows),
                "nodes": sum(r["arms"][i]["nodes"] for r in rows),
                **(
                    {
                        "never_scored": sum(not r["arms"][i]["completed_samples"] for r in rows),
                        "never_survived": sum(not r["arms"][i]["surviving_samples"] for r in rows),
                    }
                    if rows and "completed_samples" in rows[0]["arms"][i]
                    else {}
                ),
            }
            for i, name in enumerate(("parent", "candidate"))
        },
    }


def archive_example(case):
    entry, baseline = battles.battles.entrance(case["source"])
    wins = {}
    for name, path in case["wins"].items():
        path = baseline if name == "baseline" else path
        if path not in wins.values():
            wins[name] = path
        # Avoid over-representing fights with dozens of nearly identical paths.
        if len(wins) == 3:
            break
    labels_, pairs = labels(entry, wins, case["losses"])
    return {
        "seed": case["source"]["seed"],
        "method": "archive",
        "wins": wins,
        "losses": case["losses"],
        "labels": labels_,
    }, pairs


def handoff(player, entry, loss, witness, model):
    """Force exactly one different move, then let the same public player finish."""
    step = first_difference(loss, witness)
    state = branch(entry, loss, step)
    if state.observation()["scalars"][0, 31]:
        return None
    prefix = witness[: step + 1]
    if state.step(witness[step]):
        tail = {"moves": [], "stats": {"calls": 0, "nodes": 0, "seconds": 0}}
    else:
        tail = player.play(state, model)
    moves = prefix + tail["moves"]
    win, _ = replay(player.game, entry, moves, "single change")
    return {"step": step + 1, "win": win, "moves": moves, "cost": tail["stats"]}


def public_lines(earlier, current):
    """Only a win and a loss from the same entrance supply a preference."""
    before = bool(earlier["stats"]["win"])
    after = bool(current["stats"]["win"])
    if before == after:
        return {}, []
    if before:
        return {"recorded": earlier["moves"]}, [current["moves"]]
    return {"public": current["moves"]}, [earlier["moves"]]


def contrast(job):
    """Recover wins lost between two public players, reusing the first play."""
    source, earlier, parent = job
    player = battles.battles
    entry, _ = player.entrance(source)
    replay(player.game, entry, earlier["moves"], "earlier", earlier["stats"], check_overflow=True)
    model = ValueModel.load(parent)
    public = player.play(entry, model)
    wins, losses = public_lines(earlier, public)
    single = None
    if "recorded" in wins:
        # Returning to the newer model after one move isolates a possible
        # rescue. The ordinary pair still compares the two unmodified plays.
        single = handoff(player, entry, losses[0], wins["recorded"], model)
    checked, pairs = labels(entry, wins, losses)
    return {
        "seed": source["seed"],
        "method": "public comparison",
        "earlier_win": bool(earlier["stats"]["win"]),
        "public": public,
        "wins": wins,
        "losses": losses,
        "single": single,
        "labels": checked,
    }, pairs


def certify(case):
    """Recover every successful single change in a historical Watcher training game."""
    started = time.perf_counter()
    player = battles.battles
    entry, _ = player.entrance(case["source"])
    public = player.play(entry, None)
    loss = public["moves"]
    if public["stats"]["win"] or loss != case["reference"]["moves"]:
        raise ValueError("Different archived losing control")
    wins, costs = {}, {}
    for name, witness in sorted(case["wins"].items()):
        if not name.startswith("step-"):
            continue
        changed = handoff(player, entry, loss, witness, None)
        if not changed or not changed["win"] or changed["moves"] != witness:
            raise ValueError("Different archived public continuation")
        step = changed["step"]
        if name != f"step-{step}-{witness[step - 1]}":
            raise ValueError("Mislabeled archived intervention")
        wins[name] = witness
        costs[name] = changed["cost"]
    checked, pairs = labels(entry, wins, [loss])
    if not wins or len(checked) != len(wins):
        raise ValueError("Missing archived interventions")
    return {
        "seed": case["source"]["seed"],
        "method": "archived substitutions",
        "public": public,
        "continuations": costs,
        "wins": wins,
        "losses": [loss],
        "labels": checked,
        "seconds": round(time.perf_counter() - started, 6),
    }, pairs


def surviving_attempts(case, row):
    """Only consider a first change that extended the original loss."""
    if row["wins"] or "followup" in row:
        return []
    turn = case["reference"]["stats"]["end_turn"]
    return [
        i
        for i, attempt in enumerate(row["attempts"])
        if attempt["cost"].get("end_turn", attempt["turn"]) > turn
        and len(attempt["moves"]) > attempt["step"]
    ]


def followup(entry, case, previous):
    """Rank failed training branches by Heart HP before the last move, then survival."""
    endings = []
    for i in surviving_attempts(case, previous):
        line = previous["attempts"][i]["moves"]
        obs = branch(entry, line, len(line) - 1).observation()
        endings.append((int(obs["monsters"][0, 0, 3]), -int(obs["scalars"][0, 9]), i))
    if not endings:
        raise ValueError("No surviving first substitution")
    hp, turn, index = min(endings)
    first = previous["attempts"][index]
    return first, {"index": index, "boss_before_last": hp, "end_turn": -turn, "step": first["step"]}


def substitutions(entry, case, limit, first=None):
    """Latest decisions first. Skip a baseline substitution already tested at collection."""
    loss = (first or case["reference"])["moves"]
    prior = case.get("search", {}).get("single")
    tried = None
    if prior and not first:
        step = prior["step"] - 1
        tried = (step, prior["moves"][step])
    state = entry.copy()
    options = []
    for step, move in enumerate(loss):
        obs = state.observation()
        s = obs["scalars"][0]
        if not s[31] and (not first or step >= first["step"]):
            options.append(
                [
                    (step, int(s[9]), int(action))
                    for action in np.flatnonzero(obs["mask"][0])
                    if action != move and (step, action) != tried
                ]
            )
        if bool(state.step(move)) != (step + 1 == len(loss)):
            raise ValueError("Different baseline terminal step")
    return [item for group in reversed(options) for item in group][:limit]


def sweep_options(entry, case, limit, previous):
    """Resume a capped second intervention only after checking the entire tried prefix."""
    if not previous:
        return None, None, substitutions(entry, case, limit)
    first, origin = followup(entry, case, previous[0])
    if len(previous) == 1:
        return first, origin, substitutions(entry, case, limit, first)
    _, earlier = previous
    tried = earlier["attempts"]
    if (
        earlier["seed"] != case["source"]["seed"]
        or earlier["followup"] != origin
        or earlier["double"]
        or earlier["wins"]
        or not tried
        or len(tried) != earlier["substitution_limit"]
    ):
        raise ValueError("Expected an exhausted second substitution budget")
    options = substitutions(entry, case, len(tried) + limit, first)
    if options[: len(tried)] != [(a["step"] - 1, a["turn"], a["action"]) for a in tried]:
        raise ValueError("Previously tested substitutions changed")
    return first, dict(origin, skipped=len(tried)), options[len(tried) :]


def sweep(job):
    """Hand control back to the baseline after each substitution, up to two in total."""
    case, limit, *previous = job
    if limit <= 0 or case["reference"]["stats"]["win"]:
        raise ValueError("Expected a loss and a positive substitution budget")
    player = battles.battles
    entry, _ = player.entrance(case["source"])
    attempts = []
    started = time.perf_counter()
    first, origin, options = sweep_options(entry, case, limit, previous)
    loss = (first or case["reference"])["moves"]
    success = None
    for step, turn, move in options:
        alternative = handoff(player, entry, loss, [*loss[:step], move], None)
        if not alternative:
            raise ValueError("Missing substitution on a complete screen")
        attempts.append({"turn": turn, "action": move, **alternative})
        if alternative["win"]:
            success = alternative
            break
    wins = {"recorded": success["moves"]} if success else {}
    losses = [case["reference"]["moves"], loss] if first else [loss]
    checked, pairs = labels(entry, wins, losses)
    return {
        "seed": case["source"]["seed"],
        "method": "counterfactual",
        "substitution_limit": limit,
        "phase": battles.phase(case["reference"]["stats"]["end_turn"]),
        "attempts": attempts,
        "public": None,
        "single": success if not first else None,
        **({"followup": origin, "double": success} if first else {}),
        "wins": wins,
        "losses": losses,
        "labels": checked,
        "seconds": round(time.perf_counter() - started, 6),
    }, pairs


def confirm(job):
    """Try a known training witness once with the strongest current continuation."""
    case, parent = job
    player = battles.battles
    entry, baseline = player.entrance(case["source"])
    model = ValueModel.load(parent)
    public = player.play(entry, model)
    started = time.perf_counter()
    single = None
    if public["stats"]["win"]:
        wins = {"public": public["moves"]}
        losses = [case["reference"]["moves"]]
    else:
        line = public["moves"]
        # Keep the longest common prefix. Avoid attributing a distant sequence
        # of unrelated choices to the first move whenever a closer fork exists.
        paths = [baseline if key == "baseline" else path for key, path in case["wins"].items()]
        witness = max(paths, key=lambda path: (first_difference(line, path), -len(path), path))
        single = handoff(player, entry, line, witness, model)
        wins = {"recorded": witness}
        losses = [line]
        if single and single["win"]:
            if single["moves"] != witness:
                wins["single"] = single["moves"]
        elif single:
            losses.append(single["moves"])
    checked, pairs = labels(entry, wins, losses)
    return {
        "seed": case["source"]["seed"],
        "method": "known witness confirmation",
        "public": public,
        "single": single,
        "wins": wins,
        "losses": losses,
        "labels": checked,
        "seconds": round(time.perf_counter() - started, 6),
    }, pairs


def discover(job):
    """Return to the recorded world *after* the public candidate finishes.

    The original trajectory supplies a losing control. Try starting the search at
    a recent turn and, when it fails, at the entrance. Every success is replayed
    without a model. Exhausting this budget is never evidence of impossibility.
    """
    case, parent, width, back = job
    player = battles.battles
    entry, _ = player.entrance(case["source"])
    model = ValueModel.load(parent) if parent else None
    public = player.play(entry, model) if model else case["reference"]
    controls = [public["moves"]]
    wins = {}
    attempts = []
    single = None
    started = time.perf_counter()
    if public["stats"]["win"]:
        wins["public"] = controls.pop()
        if not case["reference"]["stats"]["win"]:
            controls.append(case["reference"]["moves"])
        else:
            controls.extend(case["losses"][:1])
    else:
        line = controls[0]
        turns = inspect_line(entry, line, False)
        starts = [t for t, (_, x) in turns.items() if x is not None and t <= max(turns) - back]
        for t in dict.fromkeys([max(starts, default=1), 1]):
            if turns[t][1] is None:
                continue
            step = turns[t][0]
            restore(player.game, branch(entry, line, step))
            rank = LearnedBeam(player.game, model) if model else None
            if not model and player.game.character != "watcher":
                rank = LearnedBeam(player.game, ValueModel(player.game.character, PRIOR, Search()))
            search = RecordedLines(player.game, width=width, carry=width // 2, depth=20, rank=rank)
            tail = search.finish(turns=20, first_turn=t)
            attempts.append({"turn": t, "step": step, "nodes": search.nodes})
            if search.invalid or player.game.env.pool_live:
                raise ValueError("Incomplete counterfactual search")
            if tail:
                wins["recorded"] = [*line[:step], *tail]
                break
        if wins:
            single = handoff(player, entry, line, wins["recorded"], model)
            if single and single["win"]:
                if single["moves"] != wins["recorded"]:
                    wins["single"] = single["moves"]
            elif single:
                controls.append(single["moves"])
    labels_, pairs = labels(entry, wins, controls)
    return {
        "seed": case["source"]["seed"],
        "method": "counterfactual",
        "phase": battles.phase(public["stats"]["end_turn"]),
        "attempts": attempts,
        "wins": wins,
        "losses": controls,
        "labels": labels_,
        "single": single,
        "public": public if model else None,
        "seconds": round(time.perf_counter() - started, 6),
    }, pairs
