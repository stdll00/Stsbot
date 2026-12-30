"""Collect additional Silent training battles when very few starts reach the Heart."""

from pathlib import Path

import torch
from sts_env import train_seed

from .files import digest, read

DRAFT = Path("experiments/silent-forecast/draft.json")


def draft_starts():
    """Reserve the 512 unselected parent games used to fit the card reward model."""
    return [int(train_seed(918314, i, 0)) for i in range(512)]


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
    }


def select(spec, folder, history):
    """Compare only past training supplies, never unseen starts or release results."""
    if spec["character"] != "silent" or not any("extend_dev" in r["proposal"] for r in history):
        return spec
    if spec["split"] != "train" or spec.get("seed_stream") != "train":
        raise ValueError("Training routes require a training stream")
    costs = [
        route_cost(folder.parent / f"{r['round']:03d}/supply", r["proposal"]["supply"])
        for r in history
        if "supply" in r["proposal"]
    ]
    if not costs or costs[0]["entrances"] * 4096 >= costs[0]["starts"]:
        return spec

    # Trial a different noncombat policy once. Thereafter compare how many
    # matched wins and, in a tie, Heart entrances each route supplies per hour.
    def yield_rate(name):
        same = [item for item in costs if item["route"] == name]
        seconds = max(1, sum(item["seconds"] for item in same))
        return tuple(sum(item[key] for item in same) / seconds for key in ("matched", "entrances"))

    spec = dict(spec, route_evidence=costs)
    if any(c["route"] == "combined" for c in costs) and yield_rate("combined") <= yield_rate(
        "keys"
    ):
        return spec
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
