"""Did a frozen public policy retain an effective intervention from a training fight?"""

from concurrent.futures import ProcessPoolExecutor

from scripts.verify_watcher_lines import replay
from stsbot.a20.heart_value import ValueModel
from stsbot.a20.review import describe

from . import battles, controls, teacher, trials
from .files import digest, read, write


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
            if row.get("single") and row["single"]["win"]:
                source = case["source"]
                step = row["single"]["step"] - 1
                label = next(item for item in row["labels"] if item["from"] == "recorded")
                if label["step"] != step + 1:
                    raise ValueError("Inconsistent training fork")
                yield (
                    source,
                    {
                        "round": i,
                        "parent": result["proposal"].get("parent") if row.get("public") else None,
                        "seed": row["seed"],
                        "step": step + 1,
                        "turn": label["turn"],
                        "prior": label["prior"],
                        "alternative": label["alternative"],
                        "actions": label["actions"],
                        "prefix": row["losses"][0][:step],
                    },
                )


def decision(fork, state, moves):
    obs = {k: v[0] for k, v in state.observation().items()}
    prior, alternative = fork["actions"]
    return {
        "choice": describe(obs, moves[0]),
        "chose_alternative": moves[0] == alternative,
        "chose_original": moves[0] == prior,
    }


def probe(job):
    source, fork, policies = job
    player = battles.battles
    entry, _ = player.entrance(source)
    state = teacher.branch(entry, fork["prefix"], len(fork["prefix"]))
    arms = []
    for record in policies:
        model = ValueModel.load(record)
        # Replaying the old prefix answers a different question from starting at
        # the entrance. A live player may never reach that particular decision.
        full = player.play(entry, model)
        reached = full["moves"][: len(fork["prefix"])] == fork["prefix"]
        if reached:
            suffix = full["moves"][len(fork["prefix"]) :]
            after = None
        else:
            after = player.play(state, model)
            suffix = after["moves"]
        arms.append(
            {
                "full": full,
                "after_prefix": after,
                "reached": reached,
                **decision(fork, state, suffix),
            }
        )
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
    if not target.exists():
        with ProcessPoolExecutor(
            workers, initializer=battles.setup, initargs=(candidate["character"],)
        ) as pool:
            jobs = [(source, fork, policies) for source, fork in inputs]
            outcomes = trials.cached(pool, probe, jobs, destination / "cache", group=1)
        write(target, outcomes)
    return verify(study, train, frozen, destination)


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
    player = battles.Battles(candidate["character"])
    for (source, fork), row in zip(inputs, rows, strict=True):
        if row["fork"] != fork or len(row["arms"]) != 2:
            raise ValueError("Wrong retention experiment")
        entry, _ = player.entrance(source)
        n = len(fork["prefix"])
        state = teacher.branch(entry, fork["prefix"], n)
        for arm in row["arms"]:
            full, after = arm["full"], arm["after_prefix"]
            replay(player.game, entry, full["moves"], "natural", full["stats"])
            reached = full["moves"][:n] == fork["prefix"]
            if reached != arm["reached"] or reached != (after is None):
                raise ValueError("Different public prefix")
            if after:
                replay(player.game, state, after["moves"], "at fork", after["stats"])
            moves = full["moves"][n:] if reached else after["moves"]
            if any(arm[k] != v for k, v in decision(fork, state, moves).items()):
                raise ValueError("Different choice at the recorded fork")
    return rows
