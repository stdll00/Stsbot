"""Replay v1.11 deck decisions and measure HP carried through the Act IV elite."""

import argparse
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import replay_games

from scripts import check_horizon as horizon
from scripts import seed_audit
from scripts.check_double import draw_seeds
from scripts.model_versions import check_versions, search_release, supply_release
from scripts.play_browser import play
from scripts.seed_pages import bundle_students
from scripts.train_city import fold_of
from stsbot.a20.environment import Runs, config_for

ROOT = Path("experiments/supplies-v1.11")
HERO = "watcher"
FIRST = 53
read = horizon.read


def assignments(plan, *, candidate="v1.11", baseline="v1.10", first=FIRST):
    if (
        list(plan["masters"]) != ["draw1", "draw2"]
        or plan["count"] != 4096
        or plan["hero"] != HERO
        or plan["first"] != first
        or [plan["baseline"], plan["candidate"]] != [baseline, candidate]
    ):
        raise ValueError("Unexpected Act IV benchmark")
    double = read(horizon.DOUBLE / "draws.json")
    masters = {
        **{"old_" + k: v for k, v in double["masters"].items()},
        **read(horizon.DOUBLE / "confirm.json")["masters"],
        **{"previous_" + k: v for k, v in read(horizon.ROOT / "plan.json")["masters"].items()},
        **plan["masters"],
    }
    draws = draw_seeds(masters, plan["count"], double["previous_draws"])
    return [(k, HERO, i, seed) for k in plan["masters"] for i, seed in enumerate(draws[k])]


def historical_starts():
    """Reconstruct all v1.10 baselines, including deaths against the elite."""
    heart = {r["seed"]: r for r in seed_audit.read_rows(horizon.ROOT / "history.jsonl.gz")}
    for name in ("combined", "confirm", "rows"):
        folder = horizon.ROOT if name == "rows" else horizon.DOUBLE
        for original in seed_audit.read_rows(folder / f"{name}.jsonl.gz"):
            if original["hero"] != HERO or original["floors"][1] < FIRST:
                continue
            row = original
            if name != "rows" and row["floors"][1] >= 56:
                row = heart.pop(row["seed"])
            panel, h, i, seed = seed_audit.row_key(row)
            yield (name + "-" + panel, h, i, seed), row["actions"][1] or row["actions"][0]
    if heart:
        raise ValueError("Incomplete historical sample")


def replay(schema, seed, actions):
    """Measure the first observation at floor 56. Dying at 55 contributes zero HP."""
    moves = np.array(actions, dtype=np.int32)
    obs = schema.alloc_rows(len(moves), tables=["scalars", "mask", "potions"])
    if not len(moves) or moves.min() < 0 or moves.max() >= obs["mask"].shape[1]:
        raise ValueError("Invalid Act IV moves")
    result = replay_games(
        config_for(HERO), [seed], moves, [0, len(moves)], None, obs, num_threads=1
    )
    if (
        result["status"][0]
        or result["t"][0] != len(moves)
        or not result["terminated"][0]
        or result["truncated"][0]
        or not obs["mask"][np.arange(len(moves)), moves].all()
    ):
        raise ValueError("Invalid Act IV recording")
    floors = obs["scalars"][:, schema.col("scalars", "floor")]

    def entry(floor):
        where = np.flatnonzero(floors == floor)
        if not len(where):
            raise ValueError("Missing Act IV entrance")
        return int(where[0])

    start, elite = entry(FIRST), entry(55)
    won = int(result["outcome"][0] == schema.code("outcome", "VICTORY"))
    arrived = int(floors[-1] == 56)
    hp = potions = 0
    if arrived:
        j = entry(56)
        hp = int(obs["scalars"][j, schema.col("scalars", "hp")])
        potions = int((obs["potions"][j, :, schema.col("potions", "potion_id")] > 0).sum())
    if won and not arrived:
        raise ValueError("Missing Heart entrance")
    return start, elite, [arrived, hp, potions, won]


def totals(values):
    return [len(values), *values.sum(0).tolist()]


def training():
    earlier, extra = horizon.development_sources()
    candidates = read(ROOT / "candidates.json")["arms"]
    scores = {tag: [] for tag in candidates}
    groups = []
    seen = set()
    schema = Runs(1, 0, character=HERO).schema
    for row in seed_audit.read_rows(ROOT / "training.jsonl.gz"):
        seed, prefix = row["seed"], row["prefix"]
        key = HERO, seed
        source = earlier.get(key)
        if (
            seed in seen
            or fold_of(seed) == "test"
            or (key not in extra and (not source or prefix[: len(source)] != source))
            or row["branches"].keys() != candidates.keys()
        ):
            raise ValueError("Invalid development parent or candidates")
        seen.add(seed)
        groups.append(key in extra)
        openings = {}
        for tag, suffix in row["branches"].items():
            start, elite, measures = replay(schema, seed, prefix + suffix)
            if start != len(prefix):
                raise ValueError("Changed training prefix")
            openings[tag] = suffix[: elite - start]
            scores[tag].append(measures)
        for tags in (("base", "save", "risk"), ("supply", "mix", "mixrisk"), ("thin", "curated")):
            if any(openings[t] != openings[tags[0]] for t in tags[1:]):
                raise ValueError("Combat settings changed pre-combat actions")
    if len(groups) != 77 or sum(groups) != 43:
        raise ValueError("Missing Act IV training cases")
    summary = {}
    for tag, rows in scores.items():
        data = np.array(rows)
        summary[tag] = [totals(data), totals(data[groups])]

    def rank(tag):
        all_starts, added = summary[tag]
        # Prefer retaining kills. Then weight the two mean HP improvements equally.
        return (
            all_starts[4] >= summary["base"][0][4],
            all_starts[2] * added[0] + added[2] * all_starts[0],
            all_starts[1],
        )

    return {"pick": max(("mix", "mixrisk", "curated"), key=rank), "totals": summary}


def summarize(count, pairs):
    values = np.array(pairs)
    n = len(values)
    # Resample complete pairs so the draw for the two policies is always identical.
    delta = values[:, -1, 1] - values[:, 0, 1]
    rng = np.random.default_rng(336917)
    boot = delta[rng.integers(n, size=(20000, n))].mean(1)
    report = {
        "count": count,
        "starts": n,
        "arrivals": values[:, [0, -1], 0].sum(0).tolist(),
        "hp": values[:, [0, -1], 1].sum(0).tolist(),
        "potions": values[:, [0, -1], 2].sum(0).tolist(),
        "wins": values[:, [0, -1], 3].sum(0).tolist(),
        "gained": int((delta > 0).sum()),
        "lost": int((delta < 0).sum()),
        "interval": np.quantile(boot, [0.025, 0.975]).round(2).tolist(),
    }
    if values.shape[1] == 4:
        report["isolated"] = [totals(values[:, i]) for i in (1, 2)]
    return report


def compare(schema, r, *, isolated):
    seed = int(r["seed"])
    a, b = r["actions"]
    b = a if b is None else b
    start, elite, old = replay(schema, seed, a)
    start2, elite2, new = replay(schema, seed, b)
    if (
        a[:start] != b[:start2]
        or r["floors"] != [55 + x[0] + x[3] for x in (old, new)]
        or r["hearts"] != [old[3], new[3]]
    ):
        raise ValueError("Mismatched Act IV comparison")
    if not isolated:
        return [old, new]
    preparation, combat = r["isolated"]
    _, pre_end, prepared = replay(schema, seed, a[:start] + preparation)
    _, fight_start, fought = replay(schema, seed, a[:start] + combat)
    if (
        preparation[: pre_end - start] != b[start:elite2]
        or combat[: fight_start - start] != a[start:elite]
    ):
        raise ValueError("Isolated decisions had different openings")
    return [old, prepared, fought, new]


def results():
    plan = read(ROOT / "plan.json")
    schema = Runs(1, 0, character=HERO).schema
    history = []
    fixed = seed_audit.read_rows(ROOT / "history.jsonl.gz")
    for (key, actions), row in zip(historical_starts(), fixed, strict=True):
        if key != seed_audit.row_key(row) or actions != row["actions"][0]:
            raise ValueError("Historical record does not match v1.10")
        history.append(compare(schema, row, isolated=False))
    if len(history) != 120:
        raise ValueError("Missing historical starts")
    jobs = assignments(plan)
    panels = {k: [] for k in plan["masters"]}
    for job, r in zip(jobs, seed_audit.read_rows(ROOT / "rows.jsonl.gz"), strict=True):
        if job != seed_audit.row_key(r):
            raise ValueError("Wrong draw or character")
        if r["floors"][0] >= FIRST:
            panels[job[0]].append(compare(schema, r, isolated=True))
        elif r["floors"][0] != r["floors"][1] or r["actions"][1] is not None or "isolated" in r:
            raise ValueError("Unexpected decision before Act IV")
    return {
        "history": summarize(len(history), history),
        "fresh": summarize(len(jobs), [r for rows in panels.values() for r in rows]),
        "draws": [summarize(plan["count"], rows) for rows in panels.values()],
    }


def _init(directory, variants):
    global schema, bundle, policies, load_policy
    schema = Runs(1, 0, character=HERO).schema
    bundle, policies = directory, variants
    load_policy = runpy.run_path(str(bundle / "policy.py"))["load_policy"]


def _recompute(row):
    """Regenerate the decisions from the common Act IV entrance, with no recorded suffix."""
    key = seed_audit.row_key(row)
    seed = key[-1]
    a, b = row["actions"]
    start, _, _ = replay(schema, seed, a)
    prefix = a[:start]
    expected = [a[start:], (b or a)[start:], *row.get("isolated", [])]
    for policy, suffix in zip(policies[: len(expected)], expected, strict=True):
        stats, moves = play(
            seed, policy, bundle, load_policy, HERO, prefix=prefix, start_floor=FIRST
        )
        if stats["illegal_actions"] or [m for _, m in moves[start:]] != suffix:
            raise ValueError(f"Different Act IV decisions for {key} in {policy['version']}")
    return len(expected)


def recompute(info, workers):
    base, new = search_release(info, HERO), supply_release(info, HERO)
    variants = [base, new]
    for name in ("supplies", "reserve"):
        search = {**base["search"], name: new["search"][name]}
        variants.append({**base, "search": search, "version": name})
    starts = [
        row
        for file in ("history", "rows")
        for row in seed_audit.read_rows(ROOT / f"{file}.jsonl.gz")
        if row["floors"][0] >= FIRST
    ]
    with TemporaryDirectory() as tmp:
        bundle_students(Path(tmp))
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init, initargs=(Path(tmp), variants)
        ) as pool:
            print(
                "Recomputed", sum(pool.map(_recompute, starts)), "Act IV continuations", flush=True
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute", action="store_true", help="Also rerun policy inference from floor 53"
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    manifest = check_versions()
    spec = manifest["supplyTrial"][HERO]
    dev = training()
    if dev != read(ROOT / "selection.json"):
        raise ValueError("Unexpected development scores")
    settings = read(ROOT / "candidates.json")["arms"][dev["pick"]]
    if settings != read(ROOT / "plan.json")["settings"] or settings != spec["settings"]:
        raise ValueError("Changed settings after selection")
    info = results()
    if info != spec["report"]:
        raise ValueError("Incorrect published comparison")
    print(info, flush=True)
    seed_audit.replay(seed_audit.read_rows(ROOT / "rows.jsonl.gz"), shared_until={HERO: FIRST})
    print("Verified both draws and all historical starts", flush=True)
    if args.recompute:
        recompute(manifest, args.workers)


if __name__ == "__main__":
    main()
