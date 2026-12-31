"""Compare training routes by matched Heart fights per hour on unfiltered starts."""

from functools import cache
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, train_seed

from stsbot.a20.keys import KeyGuard
from stsbot.a20.spear import DEPTH, TRIALS, WIDTH, TurnSearch

from .files import digest, read

DRAFT = Path("experiments/silent-forecast/draft.json")
BOSS = Path("experiments/silent-deck/boss.json")
FLOORS = (50, 51, 55)
PROTECTION = {"floors": list(FLOORS), "samples": TRIALS, "width": WIDTH, "depth": DEPTH}


def take_cost(costs, slot):
    checks, nodes, changes = map(int, costs[slot])
    costs[slot] = 0
    return {"reviews": checks, "simulated_steps": nodes, "changed_actions": changes}


class SilentDeckGuard:
    """Review only public deck decisions after the key-preserving action is chosen."""

    def __init__(self, game):
        from stsbot.a20.silent_deck import SilentDeck

        if game.character != "silent":
            raise ValueError("Expected a Silent training stream")
        self.deck = SilentDeck(game.schema)
        self.keys = KeyGuard(game.schema)
        self.costs = np.zeros((len(game.observe()["scalars"]), 3), dtype=np.int64)

    def correct(self, obs, active, actions):
        kind = obs["scalars"][:, self.deck.s["decision_kind"]]
        eligible = active & np.isin(kind, self.deck.kinds) & (obs["mask"].sum(1) > 1)
        for i in np.flatnonzero(eligible):
            view = {k: v[i] for k, v in obs.items()}
            prior = int(actions[i])
            edit = self.deck.review(view, prior)
            self.costs[i, 0] += 1
            if edit is None:
                continue
            move = edit["proposal"]
            mask = view["mask"]
            if not 0 <= move < len(mask) or not mask[move] or self.keys.restrict(view, move):
                raise ValueError("Unsafe Silent deck proposal")
            actions[i] = move
            self.costs[i, 2] += int(move != prior)

    def cost(self, slot):
        return take_cost(self.costs, slot)


class DefectGuard(TurnSearch):
    """Review imminent visible lethal damage before the Heart on training starts."""

    def __init__(self, game):
        if game.character != "defect":
            raise ValueError("Expected a Defect training stream")
        super().__init__(game)
        self.combat = game.schema.code("decision_kind", "COMBAT_TURN")
        self.costs = np.zeros((len(game.observe()["scalars"]), 3), dtype=np.int64)

    def correct(self, obs, active, actions):
        s, state = self.s, obs["scalars"]
        eligible = (
            active
            & (state[:, s["decision_kind"]] == self.combat)
            & (state[:, s["turn"]] > 0)
            & (state[:, s["runic_dome"]] == 0)
            & (state[:, s["obs_overflow"]] == 0)
            & (state[:, s["incoming_max"]] >= state[:, s["hp"]] + state[:, s["block"]])
        )
        for i in np.flatnonzero(eligible):
            if state[i, s["floor"]] not in FLOORS:
                continue
            mask = obs["mask"][i]
            prior = actions[i]
            if not self.allowed[prior] or (mask & self.allowed).sum() < 2:
                continue
            before = self.nodes
            actions[i] = self._sample(
                {"mask": mask}, int(state[i, s["turn"]]), prior, review=False, slot=i
            )
            self.costs[i] += (1, self.nodes - before, int(actions[i] != prior))

    def cost(self, slot):
        return take_cost(self.costs, slot)


def draft_starts():
    """Reserve the 512 unselected parent games used to fit the card reward model."""
    return [int(train_seed(918314, i, 0)) for i in range(512)]


def boss_starts():
    """Prior parent games used to build the Silent boss table, regardless of engine flag."""
    return [int(eval_seed(932841, i)) for i in range(512)]


def deck_pilot():
    """The historical deck comparison is ineligible for any learner split."""
    return [int(eval_seed(943273, i)) for i in range(4096)]


@cache
def prior_silent_panels():
    """Reserve the five independent parent streams of the upstream Act IV policies."""
    panels = ((918460, 32768), (918477, 32768), (918492, 32768), (965803, 16384), (965807, 32768))
    return tuple(int(eval_seed(master, i)) for master, n in panels for i in range(n))


def route_cost(folder, spec):
    cohort = read(folder / "cohort.json")
    rows = read(folder / "reference.jsonl.gz")
    if cohort["n"] != spec["n"] or cohort["reached"]["56"] != len(rows):
        raise ValueError("Wrong training route cohort")
    seconds = cohort.get("worker_seconds", cohort["seconds"])
    seconds += sum(row["reference"]["stats"]["seconds"] for row in rows)
    seconds += sum(row["search"]["seconds"] for row in rows if "search" in row)
    return {
        "route": spec.get("training_route", "keys"),
        "starts": cohort["n"],
        "entrances": len(rows),
        "matched": sum(bool(r["wins"] and r["losses"]) for r in rows),
        "seconds": round(seconds, 6),
        **(
            {"bosses": cohort["reached"]["50"], "shield": cohort["reached"]["55"]}
            if spec["character"] == "defect"
            else {}
        ),
    }


def attribute_rescues(rounds, history, costs):
    """Credit the original training route once per fight, including later discoveries."""
    origins = {}
    paired = set()
    supplements = iter(costs)
    for trial in history:
        path = rounds / f"{trial['round']:03d}"
        if "supply" in trial["proposal"]:
            cost = next(supplements)
            cost.update(recovered=0, followup_seconds=0.0)
            for case in read(path / "supply/reference.jsonl.gz"):
                seed = case["source"]["seed"]
                if seed in origins:
                    raise ValueError("Duplicate training route origin")
                origins[seed] = cost
                if case["wins"] and case["losses"]:
                    paired.add(seed)
        if not origins:
            continue
        rows = read(path / "teacher.jsonl.gz")
        if digest(rows) != trial["teacher"]:
            raise ValueError("Training route evidence changed")
        for row in rows:
            seed = row["seed"]
            if seed not in origins:
                continue
            cost = origins[seed]
            # The public play precedes the timer for the retrospective search.
            cost["followup_seconds"] += row.get("seconds", 0)
            if row.get("public"):
                cost["followup_seconds"] += row["public"]["stats"]["seconds"]
            if seed not in paired and row["wins"] and row["losses"] and row["labels"]:
                paired.add(seed)
                cost["recovered"] += 1
    for cost in costs:
        cost["followup_seconds"] = round(cost["followup_seconds"], 6)


def try_deck(costs):
    """Explore once both older routes supplied matches, but fewer than one per 32k starts."""
    for route in ("keys", "combined"):
        same = [c for c in costs if c["route"] == route]
        matches = sum(c["matched"] + c["recovered"] for c in same)
        if not 0 < matches * 32768 < sum(c["starts"] for c in same):
            return False
    return True


def select(spec, folder, history):
    """Compare only past training supplies, never unseen starts or release results."""
    hero = spec["character"]
    if hero not in ("silent", "defect") or (
        hero == "silent" and not any("extend_dev" in r["proposal"] for r in history)
    ):
        return spec
    if spec["split"] != "train" or spec.get("seed_stream") != "train":
        raise ValueError("Training routes require a training stream")
    costs = [
        route_cost(folder.parent / f"{r['round']:03d}/supply", r["proposal"]["supply"])
        for r in history
        if "supply" in r["proposal"]
    ]
    if not costs:
        return spec
    first = costs[0]
    if hero == "silent":
        if first["entrances"] * 4096 >= first["starts"]:
            return spec
        alternative = "combined"
    else:
        # Try the boss rescue only when there are many chances to intervene
        # and few of the starts with those fights supply a Heart entrance.
        if (
            first["bosses"] < 100
            or first["shield"] * 10 >= first["bosses"]
            or first["entrances"] * 2048 >= first["starts"]
        ):
            return spec
        alternative = "protect"

    # Give an alternate route a chance to supply several training batches.
    # With four batches, look beyond the initial collection to later rescues.
    tried = any(c["route"] == alternative for c in costs)
    mature = tried and len(costs) >= 4
    if mature:
        attribute_rescues(folder.parent, history, costs)
    # One exploratory credit per route prevents a single discovery from
    # monopolizing future budgets. Never count it in the reported wins.
    exploration = int(mature and any(c["matched"] or c["recovered"] for c in costs))

    def yield_rate(name):
        same = [item for item in costs if item["route"] == name]
        seconds = max(1, sum(c["seconds"] + c.get("followup_seconds", 0) for c in same))
        matched = sum(c["matched"] + c.get("recovered", 0) for c in same)
        return (matched + exploration) / seconds, sum(c["entrances"] for c in same) / seconds

    spec = dict(spec, route_evidence=costs)
    if mature:
        spec["route_exploration"] = exploration
    if hero == "silent" and mature:
        tried_deck = any(c["route"] == "deck" for c in costs)
        if (
            yield_rate("deck") > max(yield_rate("keys"), yield_rate("combined"))
            if tried_deck
            else try_deck(costs)
        ):
            return dict(
                spec,
                training_route="deck",
                n=8192,
                draft=digest(read(DRAFT)),
                boss=digest(read(BOSS)),
                model=spec["model"] + " + SilentDeck",
            )
    if tried and yield_rate(alternative) <= yield_rate("keys"):
        return spec
    if hero == "defect":
        return dict(
            spec,
            training_route=alternative,
            n=16384,
            protection=PROTECTION,
            model=spec["model"] + " + public turn rescue",
        )
    return dict(
        spec,
        training_route="combined",
        n=8192,
        block=512,
        width=192,
        threads=2,
        device="cpu",
        trials=4,
        draft=digest(read(DRAFT)),
        model=spec["model"].partition(" + ")[0] + " + combined",
    )


def validate(spec):
    if spec.get("training_route") == "deck":
        if (
            spec["character"] != "silent"
            or spec["split"] != "train"
            or spec.get("seed_stream") != "train"
            or spec.get("draft") != digest(read(DRAFT))
            or spec.get("boss") != digest(read(BOSS))
        ):
            raise ValueError("Invalid Silent deck training route")
        return
    if spec.get("training_route") == "protect":
        if (
            spec["character"] != "defect"
            or spec["split"] != "train"
            or spec.get("seed_stream") != "train"
            or spec.get("protection") != PROTECTION
        ):
            raise ValueError("Invalid Defect training route")
        return
    if "training_route" in spec and (
        spec["character"] != "silent"
        or spec["split"] != "train"
        or spec.get("seed_stream") != "train"
        or spec["training_route"] != "combined"
        or spec["device"] != "cpu"
        or spec["threads"] != 2
        or spec["trials"] != 4
        or spec["draft"] != digest(read(DRAFT))
    ):
        raise ValueError("Invalid training route")


@torch.inference_mode()
def collect(spec, group, start):
    """Every start, normal Neow choice. Keep the real path for every Heart entrance."""
    from scripts.silent_forecast import Pilot, Runner
    from scripts.watcher_fresh import check_terminal

    validate(spec)
    if spec.get("training_route") != "combined":
        raise ValueError("Expected the combined Silent training route")
    runner = Runner(Pilot(spec["width"], spec["training_route"]), spec["trials"])
    runs = sorted(runner.play(enumerate(group, start)), key=lambda r: r["index"])
    rows = []
    for (index, seed), game in zip(enumerate(group, start), runs, strict=True):
        if game["index"] != index or game["game_seed"] != str(seed):
            raise ValueError("Silent training stream changed")
        floor = game["floor"]
        check_terminal(floor >= 56, floor, game["outcome"], game["heart_killed"])
        row = {
            "index": index,
            "floor": floor,
            "steps": len(game["actions"]),
            "outcome": game["outcome"],
            "forecasts": len(game["forecasts"]),
            "samples": sum(len(x) for f in game["forecasts"] for x in f["results"]),
        }
        if floor >= 56:
            row.update(seed=str(seed), baseline=game["actions"])
        elif game["outcome"] == "VICTORY":
            row["act3"] = game["actions"]
        rows.append(row)
    # The runner shares a batch across all real and simulated games. Record
    # its extra decisions once per block, separately from real path lengths.
    rows[0]["block_simulated_steps"] = runner.steps - sum(r["steps"] for r in rows)
    return rows
