"""Measure each changed reward on the completed wave3/wave4 development panels.

Keep all earlier wave4 choices. For change i play wave3 starting immediately
before i, and compare to starting immediately after i. Until change i+1 both
policies coincide, so each interior outcome only needs one continuation.
Actual future draws are used solely for this retrospective audit.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games
from sts_env._native import EnvEpisode

from scripts.silent_ascent import Choices
from scripts.silent_ascent_report import replay
from scripts.silent_credit_eval import cleared, panel
from scripts.silent_offers import Continuation
from scripts.silent_summit_report import check_log
from stsbot.a20.environment import config_for
from stsbot.a20.silent_credit import RewardView
from stsbot.cli import positive, seed_value

ROOT = Path("experiments/silent-wave")
METRICS = ("clear", "heart", "kill")


def outcome(row):
    return [int(cleared(row)), int(row["floor"] >= 55), int(row["heart_killed"])]


def attribute(start, end, changes):
    """Assign the marginal outcome of accepting each choice, including reversals."""
    if not changes:
        if start != end:
            raise ValueError("Unexplained outcome change")
        return
    before = [start] + [outcome(edit["result"]) for edit in changes[1:]]
    for change, prev, after in zip(changes, before, before[1:] + [end], strict=True):
        change["before"] = prev
        change["after"] = after
        change["gain"] = [a - b for a, b in zip(after, prev, strict=True)]


def paired_prefix(control, candidate, changes):
    if (control["index"], control["game_seed"]) != (candidate["index"], candidate["game_seed"]):
        raise ValueError("Unpaired reward games")
    old, new = control["actions"], candidate["actions"]
    if not changes:
        if old != new or outcome(control) != outcome(candidate):
            raise ValueError("Different games without any changed card choices")
        return
    first = changes[0]
    t = first["step"]
    if old[:t] != new[:t] or t >= len(old) or old[t] != first["old"] or old[t] == new[t]:
        raise ValueError("First difference was not the recorded reward")


def retry_difference(control, candidate):
    """Separate a divergent potion retry from any later reward change."""
    first = next(
        (i for i, (a, b) in enumerate(zip(control["actions"], candidate["actions"])) if a != b),
        None,
    )
    if first is None:
        return None
    retries = []
    for row in (control, candidate):
        retries.extend(x for x in row["interventions"]["combat"] if x[0] == first)
    if not retries:
        return None
    if (
        len(retries) != 2
        or retries[0][1] != retries[1][1]
        or any(
            entry[2] != row["actions"][first] for entry, row in zip(retries, (control, candidate))
        )
    ):
        raise ValueError("Inconsistent potion retries")
    return first


def offers(schema, before, after, records):
    cfg = config_for("silent", ascension=0)
    base = Choices(schema, "wave3")
    candidate = Choices(schema, "wave4")
    view = RewardView(schema)
    for old, row in zip(before, after, strict=True):
        actions = row["actions"]
        n = len(actions)
        seed = int(row["game_seed"])
        replayed = schema.alloc_rows(n, tables=("scalars", "mask"))
        report = replay_games(cfg, [seed], actions, [0, n], None, replayed, num_threads=1)
        if report["status"][0] or report["t"][0] != n or not report["terminated"][0]:
            raise ValueError("Incomplete wave4 game")
        check_log(row, replayed["mask"])
        proposed = {t: a for t, a, _ in row["interventions"]["moves"]}
        state = replayed["scalars"]
        reward = state[:, view.s["decision_kind"]] == view.reward
        choices = []
        retry = retry_difference(old, row)
        if retry is not None:
            if state[retry, view.s["decision_kind"]] != base.guard.choices["COMBAT_TURN"]:
                raise ValueError("Expected a combat decision for potion re-scoring")
            choices.append(
                {
                    "step": retry,
                    "floor": int(state[retry, view.s["floor"]]),
                    "old": old["actions"][retry],
                    "new": actions[retry],
                    "retry": True,
                }
            )
        episode = EnvEpisode(cfg, seed)
        cursor = 0
        for t in np.flatnonzero(reward).tolist():
            for action in actions[cursor:t]:
                if episode.step(action):
                    raise ValueError("Game ended before the reward")
            cursor = t
            batch = episode.observation()
            obs = {k: v[0] for k, v in batch.items()}
            prior = proposed.get(t, actions[t])
            old_action = int(base.choose(obs, prior))
            if candidate.choose(obs, prior) != actions[t]:
                raise ValueError("Reward does not reproduce the logged action")
            if old_action == actions[t]:
                continue
            offer = view.describe(batch, 0)
            if not offer or offer["floor"] in (16, 33, 50):
                raise ValueError("Unexpected change outside a regular card reward")
            names = dict(zip(offer["choices"], offer["names"], strict=True))
            change = {
                "step": t,
                "act": offer["act"],
                "floor": offer["floor"],
                "old": old_action,
                "new": actions[t],
                "from": names[old_action] or "skip",
                "to": names[actions[t]] or "skip",
            }
            choices.append(change)
            if len(choices) > 1:
                # load_episode copies this state before the generator advances.
                yield episode, change
        paired_prefix(old, row, choices)
        records.append({"index": row["index"], "game_seed": row["game_seed"], "changes": choices})


@torch.inference_mode()
def continue_runs(sim, stream):
    active = np.zeros(len(sim.game.observe()["mask"]), bool)
    slots = [None] * len(active)
    finished = 0
    while True:
        moves = sim.moves(active)
        for i in np.flatnonzero(~active):
            job = next(stream, None)
            if job is None:
                break
            state, change = job
            sim.game.env.load_episode(i, state)
            slots[i] = change
            change["suffix"] = []
            moves[i] = change["old"]
            active[i] = True
        if not active.any():
            break
        for i in np.flatnonzero(active):
            slots[i]["suffix"].append(int(moves[i]))
        ended = sim.game.step(moves)["terminated"].astype(bool)
        for i in np.flatnonzero(active & ended):
            change = slots[i]
            result = sim.game.result(i)
            if result["decisions"] != change["step"] + len(change["suffix"]):
                raise ValueError("Incorrect length after branching")
            change["result"] = result
            active[i] = False
            finished += 1
            if finished % 256 == 0:
                print("continuations", finished, flush=True)
    print("completed", finished, flush=True)


def branches(rows, records):
    for row, record in zip(rows, records, strict=True):
        if row["index"] != record["index"] or row["game_seed"] != record["game_seed"]:
            raise ValueError("Wrong parent game")
        for edit in record["changes"][1:]:
            step = edit["step"]
            if (
                row["actions"][step] != edit["new"]
                or edit["suffix"][0] != edit["old"]
                or edit["old"] == edit["new"]
            ):
                raise ValueError("Invalid alternative")
            yield dict(
                edit["result"],
                index=row["index"],
                game_seed=row["game_seed"],
                actions=row["actions"][:step] + edit["suffix"],
            )


def summarize(records):
    entries = [c for r in records for c in r["changes"]]
    changes = [c for c in entries if not c.get("retry")]

    def counts(group):
        return {
            "decisions": len(group),
            **{
                label: {
                    "gain": sum(c["gain"][i] > 0 for c in group),
                    "loss": sum(c["gain"][i] < 0 for c in group),
                }
                for i, label in enumerate(METRICS)
            },
        }

    def group_by(key):
        groups = {}
        for change in changes:
            groups.setdefault(key(change), []).append(change)
        return {name: counts(group) for name, group in sorted(groups.items())}

    def category(c):
        if c["from"] == "skip":
            return "take"
        return "skip" if c["to"] == "skip" else "switch"

    def reversal(edits, i):
        return {1, -1} <= {c["gain"][i] for c in edits}

    return {
        "games": len(records),
        "changed_games": sum(any(not c.get("retry") for c in r["changes"]) for r in records),
        "potion_retries": counts([c for c in entries if c.get("retry")]),
        "reversals": {
            label: sum(
                reversal([c for c in r["changes"] if not c.get("retry")], i) for r in records
            )
            for i, label in enumerate(METRICS)
        },
        "total": counts(changes),
        "by_type": group_by(category),
        "by_act": group_by(lambda c: str(c["act"])),
        "by_pair": group_by(lambda c: c["from"] + " -> " + c["to"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=seed_value, required=True)
    p.add_argument("--episodes", type=positive, default=1024)
    p.add_argument("--batch", type=positive, default=384)
    p.add_argument(
        "--verify", action="store_true", help="Reconstruct and replay the saved interior branches"
    )
    args = p.parse_args()
    args.device = "cpu"
    args.profile = "wave3"
    torch.set_num_threads(1)
    before, after = (
        panel(args.root, "fast-" + profile, 0, args.seed, args.episodes, None)
        for profile in ("wave3", "wave4")
    )
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"credit-{args.seed}"
    dest = stem.with_suffix(".jsonl.gz")
    report = stem.with_suffix(".json")
    records = []
    sim = Continuation(args, packed=False)
    stream = offers(sim.game.schema, before, after, records)
    if args.verify:
        # Match every saved reward against the public observation before replay.
        for _ in stream:
            pass
        with gzip.open(dest, "rt", encoding="utf8") as f:
            saved = list(map(json.loads, f))
        for actual, expected in zip(saved, records, strict=True):
            for x, y in zip(actual["changes"][1:], expected["changes"][1:], strict=True):
                y.update(result=x["result"], suffix=x["suffix"])
        replay(branches(after, records), None)
    else:
        continue_runs(sim, stream)
    for a, b, record in zip(before, after, records, strict=True):
        attribute(outcome(a), outcome(b), record["changes"])
    summary = summarize(records)
    summary.update(seed=args.seed, baseline="wave3", candidate="wave4")
    if args.verify:
        if saved != records or summary != json.loads(report.read_text(encoding="utf8")):
            raise ValueError("Changed action credit or summary")
    else:
        body = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records)
        dest.write_bytes(gzip.compress(body.encode(), mtime=0))
        report.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(summary["total"], summary["reversals"])


if __name__ == "__main__":
    main()
