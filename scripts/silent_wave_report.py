"""Compare complete Silent A0 panels against the same starts, including failed runs."""

import argparse
import json
from pathlib import Path

from scripts.silent_ascent import A0_PRESETS, Choices
from scripts.silent_ascent_report import compare, replay
from scripts.silent_credit_eval import panel
from scripts.silent_summit_report import verify_runs
from stsbot.a20.environment import Runs
from stsbot.cli import positive, seed_value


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
):
    if not seeds or len(set(seeds)) != len(seeds) or candidate == baseline:
        raise ValueError("Expected distinct panels and two different profiles")
    schema = Runs(1, 0, character="silent", ascension=0).schema
    arms = (baseline, candidate)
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
                item.update(replay(rows, Choices(schema, name)))
            if name == baseline:
                before = rows
            pooled[name].extend(rows)
    data["total"] = {
        baseline: compare(pooled[baseline]),
        candidate: compare(pooled[candidate], pooled[baseline]),
    }
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("experiments/silent-wave"))
    p.add_argument("--control-root", type=Path)
    p.add_argument("--baseline", choices=A0_PRESETS, default="a0")
    p.add_argument("--candidate", choices=A0_PRESETS, default="wave")
    p.add_argument("--seeds", type=seed_value, nargs="+", required=True)
    p.add_argument("--episodes", type=positive, default=1024)
    p.add_argument(
        "--search", action="store_true", help="Use browser runs with Shield and Spear search"
    )
    p.add_argument(
        "--verify", action="store_true", help="Replay actions, results and public overrides"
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
    )
    out = json.dumps(data, allow_nan=False, indent=2)
    if args.save:
        if args.save.suffix != ".json":
            p.error("Save reports as a JSON file")
        args.save.write_text(out + "\n", encoding="utf8")
    print(json.dumps(data["total"], allow_nan=False, indent=2) if args.save else out)


if __name__ == "__main__":
    main()
