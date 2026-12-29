"""Did a frozen public policy retain an effective intervention from a training fight?"""

from concurrent.futures import ProcessPoolExecutor

from scripts.verify_watcher_lines import replay
from stsbot.a20.heart_value import ValueModel
from stsbot.a20.review import describe

from . import battles, controls, teacher, trials
from .files import digest, read, write


def fork_point(label, loss):
    step = label["step"] - 1
    if step < 0 or loss[step] != label["actions"][0]:
        raise ValueError("Inconsistent prior action at training fork")
    return {
        **{k: label[k] for k in ("step", "turn", "prior", "alternative", "actions")},
        "prefix": loss[:step],
    }


def cases(study, train, through):
    """Only training interventions. Held-out outcomes are not accepted here."""
    known = dict(train)
    for i in range(through):
        folder = trials.directory(study, i)
        result = read(folder / "result.json")
        if "supply" in result["proposal"]:
            extra = read(folder / "supply" / "reference.jsonl.gz")
            known.update({r["source"]["seed"]: r for r in extra})
        for row in read(folder / "teacher.jsonl.gz"):
            case = known[row["seed"]]
            row = teacher.origin(case, row)
            success = row.get("single") or row.get("double")
            if not success or not success["win"]:
                continue
            labels = [item for item in row["labels"] if item["from"] == "recorded"]
            fork = {
                "round": i,
                "parent": result["proposal"].get("parent") if row.get("public") else None,
                "seed": row["seed"],
                **fork_point(labels[0], row["losses"][0]),
            }
            last = fork
            if row.get("double"):
                # The second decision only exists after making the first change.
                last = fork_point(labels[1], row["losses"][1])
                if (
                    last["step"] <= fork["step"]
                    or last["prefix"] != success["moves"][: last["step"] - 1]
                ):
                    raise ValueError("Different first intervention before the second choice")
                fork["second"] = last
            if last["step"] != success["step"]:
                raise ValueError("Inconsistent training fork")
            yield case["source"], fork


def decision(fork, state, moves):
    obs = {k: v[0] for k, v in state.observation().items()}
    prior, alternative = fork["actions"]
    return {
        "choice": describe(obs, moves[0]),
        "chose_alternative": moves[0] == alternative,
        "chose_original": moves[0] == prior,
    }


def at_prefix(player, entry, fork, model, full):
    state = teacher.branch(entry, fork["prefix"], len(fork["prefix"]))
    n = len(fork["prefix"])
    reached = full["moves"][:n] == fork["prefix"]
    after = None if reached else player.play(state, model)
    suffix = full["moves"][n:] if reached else after["moves"]
    return {"after_prefix": after, "reached": reached, **decision(fork, state, suffix)}


def probe(job):
    source, fork, policies = job
    player = battles.battles
    entry, _ = player.entrance(source)
    arms = []
    for record in policies:
        model = ValueModel.load(record)
        # Replaying the old prefix answers a different question from starting at
        # the entrance. A live player may never reach that particular decision.
        full = player.play(entry, model)
        arm = {"full": full, **at_prefix(player, entry, fork, model, full)}
        if "second" in fork:
            arm["second"] = at_prefix(player, entry, fork["second"], model, full)
        arms.append(arm)
    return {"fork": fork, "arms": arms}


def evaluate(study, train, frozen, destination, workers):
    candidate = frozen["models"][1]
    policies = [controls.untrained(candidate), candidate]
    inputs = list(cases(study, train, frozen["through"]))
    trials.commit(
        destination / "binding.json",
        {
            "selection": digest(frozen),
            "sources": digest(inputs),
            "models": policies,
        },
    )
    target = destination / "retention.jsonl.gz"
    if not target.exists() and frozen["attempt"] > 1:
        # An extension may change only the development cohort. Never rerun
        # identical training interventions. Still replay the saved evidence.
        previous = destination.parents[1] / f"{frozen['attempt'] - 1:03d}/interventions"
        old = previous / "retention.jsonl.gz"
        if old.is_file():
            binding = read(previous / "binding.json")
            if binding["sources"] == digest(inputs) and binding["models"] == policies:
                write(target, read(old))
    if not target.exists():
        with ProcessPoolExecutor(
            workers, initializer=battles.setup, initargs=(candidate["character"],)
        ) as pool:
            jobs = [(source, fork, policies) for source, fork in inputs]
            outcomes = trials.cached(pool, probe, jobs, destination / "cache", group=1)
        write(target, outcomes)
    return verify(study, train, frozen, destination)


def verify_choice(player, entry, fork, arm, full):
    n = len(fork["prefix"])
    state = teacher.branch(entry, fork["prefix"], n)
    reached = full["moves"][:n] == fork["prefix"]
    after = arm["after_prefix"]
    if reached != arm["reached"] or reached != (after is None):
        raise ValueError("Different public prefix")
    if after:
        replay(player.game, state, after["moves"], "at fork", after["stats"])
    moves = full["moves"][n:] if reached else after["moves"]
    if any(arm[k] != v for k, v in decision(fork, state, moves).items()):
        raise ValueError("Different choice at the recorded fork")


def verify(study, train, frozen, destination, *, inference_pool=None):
    candidate = frozen["models"][1]
    inputs = list(cases(study, train, frozen["through"]))
    if read(destination / "binding.json") != {
        "selection": digest(frozen),
        "sources": digest(inputs),
        "models": [controls.untrained(candidate), candidate],
    }:
        raise ValueError("Different retention inputs")
    rows = read(destination / "retention.jsonl.gz")
    if inference_pool is not None:
        policies = [controls.untrained(candidate), candidate]
        jobs = [(source, fork, policies) for source, fork in inputs]
        for stored, fresh in zip(rows, inference_pool.map(probe, jobs), strict=True):
            for a, b in zip(stored["arms"], fresh["arms"], strict=True):
                for role in ("full", "after_prefix"):
                    if (a[role] or {}).get("moves") != (b[role] or {}).get("moves"):
                        raise ValueError("Different training fork inference")
                if "second" in b and (a["second"]["after_prefix"] or {}).get("moves") != (
                    b["second"]["after_prefix"] or {}
                ).get("moves"):
                    raise ValueError("Different second training fork inference")
    player = battles.Battles(candidate["character"])
    for (source, fork), row in zip(inputs, rows, strict=True):
        if row["fork"] != fork or len(row["arms"]) != 2:
            raise ValueError("Wrong retention experiment")
        entry, _ = player.entrance(source)
        for arm in row["arms"]:
            full = arm["full"]
            replay(player.game, entry, full["moves"], "natural", full["stats"])
            verify_choice(player, entry, fork, arm, full)
            if ("second" in arm) != ("second" in fork):
                raise ValueError("Missing or unexpected second training fork")
            if "second" in fork:
                verify_choice(player, entry, fork["second"], arm["second"], full)
    return rows
