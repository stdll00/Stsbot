"""Measure each changed reward, boss target or path in completed development runs.

Keep all earlier changes. For change i resume the baseline immediately
before i and compare to resuming immediately after i. Until change i+1 both
policies coincide, so each interior outcome only needs one continuation.
Actual future draws are used solely for this retrospective audit.
"""

import argparse
import gzip
import json
from itertools import pairwise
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
from stsbot.a20.silent_finisher import MONSTER
from stsbot.a20.silent_lethal import TARGET
from stsbot.a20.silent_map import PathView
from stsbot.a20.tactics import CARDS, SOURCE, VERB
from stsbot.cli import positive, seed_value

ROOT = Path("experiments/silent-wave")
METRICS = ("clear", "heart", "kill")
COMPARISONS = {
    "reward": ("wave3", "wave4", "CARD_REWARD"),
    "target": ("wave4", "wave5", "COMBAT_TURN"),
    "map": ("wave5", "wave6", "MAP"),
    "progress": ("wave6", "wave7", "CARD_REWARD"),
    "win": ("wave6", "wave8", "CARD_REWARD"),
}


def outcome(row, metrics=METRICS):
    flags = {
        "clear": cleared(row),
        "heart": row["floor"] >= 55,
        "kill": row["heart_killed"],
        "act3": row["act"] >= 3,
        "boss": row["floor"] >= 50,
    }
    return [int(flags[k]) for k in metrics]


def attribute(start, end, changes, metrics=METRICS):
    """Assign the marginal outcome of accepting each choice, including reversals."""
    if not changes:
        if start != end:
            raise ValueError("Unexplained outcome change")
        return
    before = [start] + [outcome(edit["result"], metrics) for edit in changes[1:]]
    for change, prev, after in zip(changes, before, before[1:] + [end], strict=True):
        change["before"] = prev
        change["after"] = after
        change["gain"] = [a - b for a, b in zip(after, prev, strict=True)]


def paired_prefix(control, candidate, changes):
    if (control["index"], control["game_seed"]) != (candidate["index"], candidate["game_seed"]):
        raise ValueError("Unpaired games")
    old, new = control["actions"], candidate["actions"]
    if not changes:
        if old != new or outcome(control) != outcome(candidate):
            raise ValueError("Different games without any changed choices")
        return
    first = changes[0]
    t = first["step"]
    if (
        not 0 <= t < min(len(old), len(new))
        or old[:t] != new[:t]
        or old[t] != first["old"]
        or new[t] != first["new"]
        or old[t] == new[t]
    ):
        raise ValueError("First difference was not the recorded choice")
    if any(a["step"] >= b["step"] for a, b in pairwise(changes)):
        raise ValueError("Changes must follow the original order")


def first_difference(control, candidate):
    return next(
        (i for i, (a, b) in enumerate(zip(control["actions"], candidate["actions"])) if a != b),
        None,
    )


def retry_difference(control, candidate):
    """Separate a divergent potion retry from any later policy change."""
    first = first_difference(control, candidate)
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


def duplicate_play(schema, batch, old, new, *, selection=False):
    """Require matching public card rows except for their positions in hand."""
    verb = "SELECT_CARD" if selection else "PLAY"
    if (
        VERB[old] != verb
        or VERB[new] != verb
        or SOURCE[old] == SOURCE[new]
        or TARGET[old] != TARGET[new]
    ):
        raise ValueError("Unexplained difference outside the candidate policy")
    slots = SOURCE[[old, new]]
    cards = batch["cards"][0, slots].copy()
    if selection and (
        batch["scalars"][0, schema.col("scalars", "decision_kind")]
        != schema.code("decision_kind", "HAND_SELECT")
        or not (cards[:, schema.col("cards", "loc")] == schema.code("loc", "HAND")).all()
    ):
        raise ValueError("Expected a selection from the current hand")
    cards[:, schema.col("cards", "pos")] = 0
    damage = batch["hand_dmg"][0, slots]
    if not np.array_equal(*cards) or not np.array_equal(*damage):
        raise ValueError("Different card attributes or damage")
    return CARDS[cards[0, 0]]


def labels(kind, view, batch, old, new):
    if kind == "target":
        if (
            VERB[old] != "PLAY"
            or VERB[new] != "PLAY"
            or SOURCE[old] != SOURCE[new]
            or min(TARGET[old], TARGET[new]) < 0
            or TARGET[old] == TARGET[new]
        ):
            raise ValueError("Expected a change of target on the same card")
        monsters = batch["monsters"][0]
        return {
            "card": CARDS[batch["cards"][0, SOURCE[old], 0]],
            "from": MONSTER[monsters[TARGET[old], 0]],
            "to": MONSTER[monsters[TARGET[new], 0]],
            "old_target": int(TARGET[old]),
            "new_target": int(TARGET[new]),
        }
    offer = view.describe(batch, 0)
    if not offer or (COMPARISONS[kind][2] == "CARD_REWARD" and offer["floor"] in (16, 33, 50)):
        raise ValueError("Unexpected change outside an eligible decision")
    names = dict(zip(offer["choices"], offer["names"], strict=True))
    return {"from": names[old] or "skip", "to": names[new] or "skip"}


def offers(schema, before, after, records, kind="reward"):
    cfg = config_for("silent", ascension=0)
    previous, current, screen = COMPARISONS[kind]
    base, candidate = Choices(schema, previous), Choices(schema, current)
    view = PathView(schema) if kind == "map" else RewardView(schema)
    decision = schema.code("decision_kind", screen)
    for old, row in zip(before, after, strict=True):
        actions = row["actions"]
        n = len(actions)
        seed = int(row["game_seed"])
        replayed = schema.alloc_rows(n, tables=("scalars", "mask"))
        report = replay_games(cfg, [seed], actions, [0, n], None, replayed, num_threads=1)
        if report["status"][0] or report["t"][0] != n or not report["terminated"][0]:
            raise ValueError("Incomplete candidate game")
        check_log(row, replayed["mask"])
        proposed = {t: a for t, a, _ in row["interventions"]["moves"]}
        state = replayed["scalars"]
        eligible = state[:, view.s["decision_kind"]] == decision
        if kind == "target":
            eligible &= state[:, view.s["floor"]] == 33
        choices = []
        retry = retry_difference(old, row)
        first = first_difference(old, row)
        # Different batch shapes can break a tie between copies of one card.
        # Keep that first action in the trajectory, outside the policy credit.
        if first is not None and not eligible[first]:
            screen_kind = state[first, view.s["decision_kind"]]
            selecting = screen_kind == schema.code("decision_kind", "HAND_SELECT")
            if not selecting and screen_kind != base.guard.choices["COMBAT_TURN"]:
                raise ValueError("Unexpected first difference outside combat")
            entry = {
                "step": first,
                "floor": int(state[first, view.s["floor"]]),
                "old": old["actions"][first],
                "new": actions[first],
            }
            if retry is not None and not selecting:
                entry["retry"] = True
            else:
                if any(
                    t == first for game in (old, row) for t, _, _ in game["interventions"]["moves"]
                ):
                    raise ValueError("Unexpected combat override")
                prefix = EnvEpisode(cfg, seed)
                for action in actions[:first]:
                    if prefix.step(action):
                        raise ValueError("Invalid duplicate card prefix")
                entry["duplicate"] = duplicate_play(
                    schema, prefix.observation(), entry["old"], entry["new"], selection=selecting
                )
                if selecting:
                    entry["selection"] = True
            choices.append(entry)
        episode = EnvEpisode(cfg, seed)
        cursor = 0
        for t in np.flatnonzero(eligible).tolist():
            for action in actions[cursor:t]:
                if episode.step(action):
                    raise ValueError("Game ended before the decision")
            cursor = t
            batch = episode.observation()
            obs = {k: v[0] for k, v in batch.items()}
            prior = proposed.get(t, actions[t])
            old_action = int(base.choose(obs, prior))
            if candidate.choose(obs, prior) != actions[t]:
                raise ValueError("Policy does not reproduce the logged action")
            if old_action == actions[t]:
                continue
            change = {
                "step": t,
                "act": int(state[t, view.s["act"]]),
                "floor": int(state[t, view.s["floor"]]),
                "old": old_action,
                "new": actions[t],
                **labels(kind, view, batch, old_action, actions[t]),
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


def summarize(records, kind="reward", metrics=METRICS):
    def changed(edit):
        return not edit.get("retry") and not edit.get("duplicate")

    entries = [c for r in records for c in r["changes"]]
    changes = [c for c in entries if changed(c)]

    def counts(group):
        return {
            "decisions": len(group),
            **{
                label: {
                    "gain": sum(c["gain"][i] > 0 for c in group),
                    "loss": sum(c["gain"][i] < 0 for c in group),
                }
                for i, label in enumerate(metrics)
            },
        }

    def group_by(key):
        groups = {}
        for change in changes:
            groups.setdefault(key(change), []).append(change)
        return {name: counts(group) for name, group in sorted(groups.items())}

    def category(c):
        if kind == "target":
            return c["card"]
        if kind == "map":
            return "same_room" if c["from"] == c["to"] else "different_room"
        if c["from"] == "skip":
            return "take"
        return "skip" if c["to"] == "skip" else "switch"

    def reversal(edits, i):
        return {1, -1} <= {c["gain"][i] for c in edits}

    summary = {
        "games": len(records),
        "changed_games": sum(any(changed(c) for c in r["changes"]) for r in records),
        "potion_retries": counts([c for c in entries if c.get("retry")]),
        "reversals": {
            label: sum(reversal([c for c in r["changes"] if changed(c)], i) for r in records)
            for i, label in enumerate(metrics)
        },
        "total": counts(changes),
        "by_type": group_by(category),
        "by_act": group_by(lambda c: str(c["act"])),
        "by_pair": group_by(lambda c: c["from"] + " -> " + c["to"]),
    }
    copies = [c for c in entries if c.get("duplicate")]
    if plays := [c for c in copies if not c.get("selection")]:
        summary["duplicate_plays"] = counts(plays)
    if selections := [c for c in copies if c.get("selection")]:
        summary["duplicate_selections"] = counts(selections)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=seed_value, required=True)
    p.add_argument("--kind", choices=COMPARISONS, default="reward")
    p.add_argument("--episodes", type=positive, default=1024)
    p.add_argument("--batch", type=positive, default=384)
    p.add_argument(
        "--verify", action="store_true", help="Reconstruct and replay the saved interior branches"
    )
    args = p.parse_args()
    args.device = "cpu"
    args.profile, candidate, _ = COMPARISONS[args.kind]
    metrics = METRICS if args.kind == "reward" else ("act3", "boss", *METRICS)
    torch.set_num_threads(1)
    before, after = (
        panel(args.root, "fast-" + profile, 0, args.seed, args.episodes, None)
        for profile in (args.profile, candidate)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "credit" if args.kind == "reward" else "credit-" + args.kind
    stem = args.output / f"{prefix}-{args.seed}"
    dest = stem.with_suffix(".jsonl.gz")
    report = stem.with_suffix(".json")
    records = []
    sim = Continuation(args, packed=False)
    stream = offers(sim.game.schema, before, after, records, args.kind)
    if args.verify:
        # Match every saved choice against the public observation before replay.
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
        attribute(outcome(a, metrics), outcome(b, metrics), record["changes"], metrics)
    summary = summarize(records, args.kind, metrics)
    summary.update(seed=args.seed, baseline=args.profile, candidate=candidate)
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
