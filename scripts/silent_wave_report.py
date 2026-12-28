"""Compare complete Silent A0 panels against the same starts, including failed runs."""

import argparse
import json
import runpy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import replay_episodes

from scripts.silent_ascent import A0_PRESETS, Choices
from scripts.silent_ascent_eval import TEMPO_PRESETS, make_rescue, make_tempo
from scripts.silent_ascent_report import compare, replay
from scripts.silent_credit_eval import cleared, panel
from scripts.silent_summit_report import verify_runs
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.route import EVENTS
from stsbot.a20.tactics import VERB
from stsbot.cli import positive, seed_value

PROFILES = (
    *A0_PRESETS,
    *(name + "_rescue" for name in A0_PRESETS),
    *(name + "_tempo" for name in TEMPO_PRESETS),
)


def verify_searches(rows, guard, kind):
    """Rebuild each overridden decision and recompute the public simulation."""
    from scripts.seed_pages import bundle_students

    cfg = config_for("silent", ascension=0)
    game = Runs(1, 0, character="silent", ascension=0)
    counts = Counter()
    floor = game.schema.col("scalars", "floor")
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        bundle_students(folder)
        load = runpy.run_path(str(folder / "policy.py"))["load_policy"]
        search = {"rescue": make_rescue, "tempo": make_tempo}[kind](game, load, folder)
        for row in rows:
            actions = row["actions"]
            log = row["interventions"][kind]
            if kind == "rescue" and row.get("rescues") != len(log):
                raise ValueError("Wrong number of rescue interventions")
            for step, old, new in log:
                if step == 0:
                    raise ValueError(f"Unexpected {kind} at the starting blessing")
                # Loading the engine state alone leaves Runs.observe() on an
                # older ring slot. Execute the last prefix action to refresh it.
                states, _ = replay_episodes(
                    cfg,
                    [int(row["game_seed"])],
                    actions,
                    [0, len(actions)],
                    [step - 1],
                    num_threads=1,
                )
                if states[0] is None:
                    raise ValueError(f"Invalid {kind} prefix")
                game.env.load_episode(0, states[0])
                if game.step([actions[step - 1]])["terminated"][0]:
                    raise ValueError(f"Run ended before {kind}")
                obs = {k: v[0] for k, v in game.observe().items()}
                if search.choose(obs, old) != new or guard.restrict(obs, new):
                    raise ValueError(f"{kind} does not reproduce the logged decision")
                counts[str(int(obs["scalars"][floor]))] += 1
    return dict(counts)


def first_differences(schema, controls, candidates):
    """Partition whole-run changes by the first different decision, once per seed.

    A change here can alter the entire suffix. Only matched continuations
    that hold the later policy fixed estimate a single action's effect.
    """
    branches = []
    groups = {}
    for before, after in zip(controls, candidates, strict=True):
        if before["game_seed"] != after["game_seed"]:
            raise ValueError("Unpaired games")
        old, new = before["actions"], after["actions"]
        t = next((k for k, (a, b) in enumerate(zip(old, new)) if a != b), None)
        if t is None:
            keys = ("outcome", "floor", "act", "heart_killed")
            if old != new or any(before[k] != after[k] for k in keys):
                raise ValueError("Inconsistent result for identical decisions")
        else:
            branches.append((before, after, t))

    kind = schema.col("scalars", "decision_kind")
    event = schema.col("scalars", "event_id")
    floor = schema.col("scalars", "floor")
    for start in range(0, len(branches), 32):
        rows = branches[start : start + 32]
        offsets = np.cumsum([0] + [len(b["actions"]) for b, _, _ in rows])
        states, _ = replay_episodes(
            config_for("silent", ascension=0),
            [int(b["game_seed"]) for b, _, _ in rows],
            [a for b, _, _ in rows for a in b["actions"]],
            offsets,
            [t for _, _, t in rows],
            num_threads=2,
        )
        for episode, (before, after, t) in zip(states, rows, strict=True):
            if episode is None:
                raise ValueError("Cannot replay shared prefix")
            obs = episode.observation()
            moves = [before["actions"][t], after["actions"][t]]
            if not all(0 <= a < obs["mask"].shape[1] and obs["mask"][0, a] for a in moves):
                raise ValueError("Illegal move at first difference")
            state = obs["scalars"][0]
            key = schema.enums["decision_kind"][state[kind]]
            if key == "EVENT":
                key += "/" + EVENTS[state[event]]
            elif key == "COMBAT_TURN":
                key += "/potion" if VERB[moves[0]] == "USE_POTION" else f"/{state[floor]}"
            group = groups.setdefault(key, Counter())
            group["runs"] += 1
            for label, flag in (("clear", cleared), ("kill", lambda r: r["heart_killed"])):
                group[label + "_gain"] += flag(after) > flag(before)
                group[label + "_loss"] += flag(before) > flag(after)
    return {"same": len(controls) - len(branches), "changed": groups}


def paired(
    root,
    seeds,
    episodes,
    *,
    baseline="a0",
    candidate="wave",
    control_root=None,
    search=False,
    verify=False,
    changes=False,
):
    if not seeds or len(set(seeds)) != len(seeds) or candidate == baseline:
        raise ValueError("Expected distinct panels and two different profiles")
    schema = Runs(1, 0, character="silent", ascension=0).schema
    arms = (baseline, candidate)
    if not search and any(name.endswith(("_rescue", "_tempo")) for name in arms):
        raise ValueError("A combat search requires a search panel")
    pooled = {name: [] for name in arms}
    data = {"search": search, "verified": verify, "episodes_per_seed": episodes, "panels": {}}
    for seed in seeds:
        group = data["panels"][str(seed)] = {}
        before = None
        for name in arms:
            arm = f"climb-{name}_spear" if search else f"fast-{name}"
            source = control_root if name == baseline and control_root else root
            rows = panel(source, arm, 0, seed, episodes, None)
            item = group[name] = compare(rows, before)
            if verify:
                item.update(verify_runs(rows))
                rule = Choices(schema, name.removesuffix("_rescue").removesuffix("_tempo"))
                item.update(replay(rows, rule))
                for kind, key in (("rescue", "rescues_by_floor"), ("tempo", "tempo_by_floor")):
                    if name.endswith("_" + kind):
                        item[key] = verify_searches(rows, rule.guard, kind)
                    elif any(kind in r.get("interventions", {}) for r in rows):
                        raise ValueError(f"Unexpected {kind} intervention log")
            if name == baseline:
                before = rows
            pooled[name].extend(rows)
    data["total"] = {
        baseline: compare(pooled[baseline]),
        candidate: compare(pooled[candidate], pooled[baseline]),
    }
    if changes:
        data["first_differences"] = first_differences(schema, pooled[baseline], pooled[candidate])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("experiments/silent-wave"))
    p.add_argument("--control-root", type=Path)
    p.add_argument("--baseline", choices=PROFILES, default="a0")
    p.add_argument("--candidate", choices=PROFILES, default="wave")
    p.add_argument("--seeds", type=seed_value, nargs="+", required=True)
    p.add_argument("--episodes", type=positive, default=1024)
    p.add_argument(
        "--search", action="store_true", help="Use browser runs with Shield and Spear search"
    )
    p.add_argument(
        "--verify", action="store_true", help="Replay actions, results and public overrides"
    )
    p.add_argument(
        "--changes", action="store_true", help="Group paired flips by the first changed decision"
    )
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    data = paired(
        args.root,
        args.seeds,
        args.episodes,
        baseline=args.baseline,
        candidate=args.candidate,
        control_root=args.control_root,
        search=args.search,
        verify=args.verify,
        changes=args.changes,
    )
    out = json.dumps(data, allow_nan=False, indent=2)
    if args.save:
        if args.save.suffix != ".json":
            p.error("Save reports as a JSON file")
        args.save.write_text(out + "\n", encoding="utf8")
    print(json.dumps(data["total"], allow_nan=False, indent=2) if args.save else out)


if __name__ == "__main__":
    main()
