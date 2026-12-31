"""Search each adjacent pair of actual Silent A20H rewards with a frozen combat actor."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games, train_seed
from sts_env._native import EnvEpisode

from scripts.play_browser import parse_seed
from scripts.silent_double import seed_text
from scripts.silent_forecast import CONFIG, DEFAULT_BATCH, Pilot, Run, Runner, play, write_rows
from scripts.silent_horizon_fit import read
from stsbot.a20.silent_pairs import alternative, recommend

TRAIN = 918540
BLOCK = 256
RESULT = ("floor", "act", "hp", "keys", "outcome", "heart_killed", "last_encounter")


def decision(offer, step, prior):
    other = alternative(offer, prior)
    if other is not None:
        return dict(offer, step=step, prior=prior, other=other)


def parent_offers(schema, view, parent):
    """Walk the real prefix once. Fork at every eligible offer, irrespective of the outcome."""
    actions = parent["actions"]
    seed = int(parent["game_seed"])
    n = len(actions)
    out = schema.alloc_rows(n, tables=("scalars", "mask"))
    result = replay_games(CONFIG, [seed], actions, [0, n], None, out, num_threads=1)
    if result["status"][0] or not result["terminated"][0] or result["t"][0] != n:
        raise ValueError("Invalid parent trajectory")
    eligible = (out["scalars"][:, view.s["decision_kind"]] == view.reward) & (
        out["mask"].sum(1) > 1
    )
    episode = EnvEpisode(CONFIG, seed)
    pos = 0
    for t in np.flatnonzero(eligible).tolist():
        for m in actions[pos:t]:
            if episode.step(m):
                raise ValueError("Parent ended before offer")
        pos = t
        offer = decision(view.describe(episode.observation(), 0), t, actions[t])
        if offer:
            yield episode, offer


def fork(index, seed, actions, previous, episode, action):
    run = Run(index, seed, actions, previous=previous, offset=len(actions))
    run.episode = episode.copy()
    return run.episode, action, run


def previous_map(row, step):
    if "after" in row:
        return None  # The optional retry is in Act III, after the route planner stops.
    return next(
        ((f["floor"], f["turn"]) for f in reversed(row["forecasts"]) if f["step"] < step),
        None,
    )


def eligible(row, offer):
    # Do not spend the retry budget on another branch already searched in the first pass.
    return "after" not in row or (offer["floor"] >= 34 and offer["step"] > row["after"])


class PairRunner(Runner):
    """Share the original line and each single edit across overlapping pairs.

    With the first choice unchanged, both leaves are already accounted for:
    the parent and the single change at its next offer. With the first choice
    changed, branch once at *that path's* next eligible offer, if it exists.
    """

    def __init__(self, pilot, rows):
        super().__init__(pilot, 4)
        self.rows = rows
        self.view = pilot.plan.rewards

    def starts(self):
        for i, row in enumerate(self.rows):
            row["branches"] = []
            for ep, offer in parent_offers(self.game.schema, self.view, row):
                if not eligible(row, offer):
                    continue
                j = len(row["branches"])
                row["branches"].append({"first": offer})
                t = offer["step"]
                yield fork(
                    (i, j, "single"),
                    int(row["game_seed"]),
                    row["actions"][:t],
                    previous_map(row, t),
                    ep,
                    offer["other"],
                )

    def fill(self, starts, moves):
        # Bound live episode copies by the batch, even for long training panels.
        need = max(0, len(self.active) - int(self.active.sum()) - len(self.ready))
        self.ready.extend(itertools.islice(starts, need))
        super().fill(iter(()), moves)

    def pause(self, obs, moves):
        super().pause(obs, moves)
        reward = obs["scalars"][:, self.view.s["decision_kind"]] == self.view.reward
        for k in np.flatnonzero(self.real & reward):
            run = self.slots[k]
            i, j, kind = run.index
            root = self.rows[i]["branches"][j]
            if kind != "single" or "second" in root:
                continue
            offer = decision(self.view.describe(obs, k), len(run.actions), int(moves[k]))
            if offer:
                root["second"] = offer
                self.ready.append(
                    fork(
                        (i, j, "double"),
                        run.seed,
                        run.actions.copy(),
                        run.previous,
                        run.snapshot(),
                        offer["other"],
                    )
                )

    @torch.inference_mode()
    def search(self):
        for run in self.play(self.starts()):
            i, j, kind = run["index"]
            root = self.rows[i]["branches"][j]
            at = root["first" if kind == "single" else "second"]["step"]
            root[kind] = {k: run[k] for k in RESULT}
            root[kind]["suffix"] = run["actions"][at:]
        for row in self.rows:
            for root in row["branches"]:
                if "single" not in root or ("double" in root) != ("second" in root):
                    raise RuntimeError("Incomplete search")
        return self.rows


def grid(row, j):
    """Return the feasible continuations, grouped by the first choice, prior first."""
    roots = row["branches"]
    root = roots[j]
    original = [row]
    changed = [root["single"]]
    if j + 1 < len(roots):
        original.append(roots[j + 1]["single"])
    if "second" in root:
        changed.append(root["double"])
    return original, changed


def actions_for(row, root, kind):
    t = root["first"]["step"]
    actions = row["actions"][:t] + root["single"]["suffix"]
    if kind == "double":
        actions = actions[: root["second"]["step"]] + root["double"]["suffix"]
    return actions


def retry(row):
    """One later pair on a new route to the Heart. Never recurse or select by final HP."""
    if "after" in row or row["floor"] >= 56:
        return None
    options = [
        (root, kind)
        for kind in ("single", "double")
        for root in row["branches"]
        if kind in root and root[kind]["floor"] >= 56
    ]
    if not options or any(root[kind]["heart_killed"] for root, kind in options):
        return None
    # Prefer fewer edits, then an earlier offer. Even for a single edit, the
    # next offer on this path was already included in its two-offer search.
    root, kind = options[0]
    return {
        "index": row["index"],
        "game_seed": row["game_seed"],
        "initial": root["first"]["step"],
        "original": kind,
        "after": root.get("second", root["first"])["step"],
        "actions": actions_for(row, root, kind),
        **{k: root[kind][k] for k in RESULT},
    }


def train_parent(row, index):
    if (
        row["index"] != index
        or "after" in row
        or row["split"] != "train"
        or row["seed"] != TRAIN
        or row["game_seed"] != str(train_seed(TRAIN, index, 0))
        or row["variant"] != "combined"
        or row["swap"]
        or row["trials"] != 4
        or row["ascension"] != 20
        or row["start_floor"]
        or row["illegal_actions"]
        or len(row["actions"]) != row["decisions"]
    ):
        raise ValueError(f"Expected unselected training parent {index}")
    return row


def collect(pilot, parents, output):
    start = time.monotonic()
    source = read(parents)
    index = None
    while rows := list(itertools.islice(source, BLOCK)):
        if index is None:
            index = rows[0]["index"]
        for j, row in enumerate(rows):
            train_parent(row, index + j)
        path = output / f"{index:05d}.jsonl.gz"
        if path.exists():
            for parent, row in zip(rows, read(path), strict=True):
                row.pop("branches")
                if parent != row:
                    raise ValueError(f"Different parents in {path}")
        else:
            runner = PairRunner(pilot, rows)
            runner.search()
            write_rows(path, rows)
            print(
                path.name,
                sum(len(r["branches"]) for r in rows),
                "offers",
                runner.steps,
                "steps",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
        index += len(rows)
    if index is None:
        raise ValueError("No training parents")


def name(offer, key):
    i = offer["choices"].index(offer[key])
    return (offer["names"][i] or "SKIP") + ("+" if offer["up"][i] else "")


def card_names(offer):
    return [n + ("+" if up else "") for n, up in zip(offer["names"], offer["up"], strict=True) if n]


def select_offer(row, *, floor=None, step=None):
    """Address one decision on the actual route, including same-floor rewards."""
    offers = [root["first"] for root in row["branches"]]
    if (floor is None) == (step is None):
        raise ValueError("Specify one reward floor or step")
    field, value = ("floor", floor) if floor is not None else ("step", step)
    matches = [o for o in offers if o[field] == value]
    if len(matches) != 1:
        available = ", ".join(f"F{o['floor']} at step {o['step']}" for o in matches or offers)
        raise ValueError(
            f"Found {len(matches)} offers at {field} {value}. "
            f"Use --sample-step to select one of: {available or 'no eligible rewards'}"
        )
    return matches[0]


def save_viewer(path, rows, samples=None, *, policies=None, plays=None):
    """A portable report. Keep visible offers and actual endings, omit the long action logs."""

    def screen(offer):
        result = {
            "floor": offer["floor"],
            "step": offer["step"],
            "hp": offer["hp"],
            "size": offer["deck_size"],
            "cards": card_names(offer),
            "moves": [name(offer, k) for k in ("prior", "other")],
        }
        if policies is not None:
            result["picks"] = {
                mode: int(p is not None and recommend(offer, offer["prior"], p) == offer["other"])
                for mode, p in policies.items()
            }
        return result

    def ending(result):
        return {k: result[k] for k in ("floor", "last_encounter", "heart_killed", "hp")}

    cases = []
    retries = {row["game_seed"]: row for row in rows if "after" in row}
    for row in rows:
        roots = []
        follow = retries.get(row["game_seed"])
        sample = (samples or {}).get((row["game_seed"], "after" in row))
        for root in row["branches"]:
            item = {"first": screen(root["first"]), "single": ending(root["single"])}
            if "second" in root:
                item.update(second=screen(root["second"]), double=ending(root["double"]))
            if sample and root["first"]["step"] == sample["step"]:
                item["sample"] = sample
            if follow and root["first"]["step"] == follow["initial"]:
                item["resume"] = int(follow["original"] == "double")
            roots.append(item)
        cases.append(
            {
                "seed": seed_text(row["game_seed"]),
                "base": ending(row),
                "roots": roots,
                "retry": "after" in row,
                "public_case": row.get("public_case"),
                "initial": follow["initial"] if follow else None,
                "plays": plays[seed_text(row["game_seed"])] if plays else None,
            }
        )
    template = Path(__file__).with_name("silent_pairs_view.html").read_text(encoding="utf8")
    payload = json.dumps(cases, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(template.replace("__CASES__", payload), encoding="utf8")


def show(row):
    for j, root in enumerate(row["branches"]):
        first = root["first"]
        before = row["branches"][j + 1]["first"] if j + 1 < len(row["branches"]) else None
        for i, line in enumerate(grid(row, j)):
            second = root.get("second") if i else before
            for k, result in enumerate(line):
                a = f"F{first['floor']} " + name(first, ("prior", "other")[i])
                b = f"F{second['floor']} " + name(second, ("prior", "other")[k]) if second else "-"
                print(
                    a,
                    "->",
                    b,
                    ":",
                    result["floor"],
                    result["last_encounter"],
                    "Heart kills",
                    result["heart_killed"],
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--game", type=parse_seed, help="Inspect one seed; excluded from training")
    source.add_argument("--parents", type=Path, help="Training shard from silent_forecast combined")
    p.add_argument(
        "--retry", action="store_true", help="Try one later pair on a newly found Heart loss"
    )
    p.add_argument("--output-dir", type=Path)
    sample = p.add_mutually_exclusive_group()
    sample.add_argument(
        "--sample-floor", type=int, help="Resample both choices on this floor of the original route"
    )
    sample.add_argument(
        "--sample-step", type=int, help="Select an offer by number of actions already taken"
    )
    p.add_argument("--draws", type=int, help="Paired worlds for the selected offer (default 32)")
    args = p.parse_args()
    sampling = args.sample_floor is not None or args.sample_step is not None
    if sampling and (args.game is None or args.output_dir is None):
        p.error("Sampling requires --game and --output-dir")
    if args.draws is not None and (not sampling or not 1 <= args.draws <= 4096):
        p.error("Use --draws 1..4096 with --sample-floor or --sample-step")
    torch.set_num_threads(1)
    if args.game is not None:
        row = play([(0, args.game)], "combined")[0]
        row.update(variant="combined", split="game", swap=False, trials=4)
        pilot = Pilot(32, "combined")
        PairRunner(pilot, [row]).search()
        show(row)
        rows = [row]
        if args.retry and (second := retry(row)):
            PairRunner(pilot, [second]).search()
            print("Act III retry after", second["original"], "at step", second["initial"])
            show(second)
            rows.append(second)
        if args.output_dir:
            write_rows(args.output_dir / f"game-{args.game}.jsonl.gz", rows)
            save_viewer(args.output_dir / f"{seed_text(args.game)}.html", rows)
        if sampling:
            from scripts.silent_pairs_report import sample_game

            try:
                offer = select_offer(row, floor=args.sample_floor, step=args.sample_step)
            except ValueError as error:
                p.error(str(error))
            sample_game(row, offer, args.draws or 32, args.output_dir)
    elif args.retry:
        p.error("For training, run --retry in silent_pairs_report after collecting all shards")
    elif args.output_dir:
        collect(Pilot(DEFAULT_BATCH, "combined"), args.parents, args.output_dir)
    else:
        p.error("Specify --output-dir for training")


if __name__ == "__main__":
    main()
