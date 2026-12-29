"""Compare Silent A20H boss horizons on every recorded floor-50 entrance."""

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games

from scripts.play_browser import ALPHABET
from scripts.silent_forecast import CONFIG, DATA, DEFAULT_BATCH, Pilot, Run, Runner, write_rows
from scripts.silent_horizon_fit import read
from scripts.verify_silent_forecast import STAGES as ORIGINAL_FLOORS
from scripts.verify_silent_forecast import replay, save_report, validate
from stsbot.a20.build import BOSSES
from stsbot.a20.environment import Runs
from stsbot.a20.silent_forecast import BOSS_FLOORS, DOUBLE_MODES, Decision

ROOT = DATA.parent / "silent-double"
BLOCK = 360
TRIALS = 4
FLOORS = (50, 51, 52, 55, 56)
STAGES = (*map(str, FLOORS), "heart_killed")


def load_panel(panel):
    """Match the archive to every qualifying start in the earlier experiment."""
    reference = ROOT / panel / "source" if panel == "fresh" else DATA / panel
    report = json.loads((reference / "summary.json").read_text(encoding="utf8"))
    seed, start, games = (report[k] for k in ("seed", "start", "games"))
    expected = []
    with gzip.open(reference / "milestones.csv.gz", "rt", encoding="utf8") as f:
        for index, line in zip(range(start, start + games), csv.DictReader(f), strict=True):
            if int(line["index"]) != index:
                raise ValueError("Unexpected order of original runs")
            if line["combined"] in ("50", "51", "55", "56", "heart_killed"):
                expected.append((index, line["combined"]))
    if len(expected) != report["arms"]["combined"]["counts"]["50"]:
        raise ValueError("Missing starts in the original comparison")
    rows = list(read(ROOT / panel / "combined.jsonl.gz"))
    for row, (index, last) in zip(rows, expected, strict=True):
        if validate(row, seed, index) != ("combined", False, TRIALS):
            raise ValueError("Expected a combined start")
        # The original report grouped floors 52–54 under 51.
        highest = max((f for f in ORIGINAL_FLOORS if row["floor"] >= f), default=0)
        stage = "heart_killed" if row["heart_killed"] else str(highest)
        if stage != last:
            raise ValueError("Unexpected original result")
    for i in range(0, len(rows), 96):
        replay(rows[i : i + 96], Counter())
    return seed, start, games, rows


def observe_boss(schema, row):
    """Locate forced transitions for offline replay, and record actual entry resources."""
    moves = row["actions"]
    n = len(moves)
    obs = schema.alloc_rows(n, ["scalars", "potions", "mask"])
    result = replay_games(CONFIG, [int(row["game_seed"])], moves, [0, n], None, obs, num_threads=1)
    if result["status"][0] or not result["terminated"][0] or result["t"][0] != n:
        raise ValueError("Incomplete boss replay")
    state = obs["scalars"]
    floors = state[:, schema.col("scalars", "floor")]
    trace = {}
    for f in (50, 51):
        at = np.flatnonzero(floors == f)
        if not len(at):
            continue
        t = int(at[0])
        mask = obs["mask"][t - 1]
        if (
            not t
            or state[t - 1, schema.col("scalars", "decision_kind")]
            != schema.code("decision_kind", "MAP")
            or mask.sum() != 1
            or mask.argmax() != moves[t - 1]
        ):
            raise ValueError("Expected a forced boss entrance")
        trace[f] = {
            "step": t,
            "boss": BOSSES[state[t, schema.col("scalars", "act_boss_id")]],
            "hp": int(state[t, schema.col("scalars", "hp")]),
            "potions": int(
                np.count_nonzero(obs["potions"][t, :, schema.col("potions", "potion_id")])
            ),
        }
    if 50 not in trace or (51 in trace) != (row["floor"] >= 51):
        raise ValueError("Missing boss entrance")
    return trace


def checkpoint(row, step):
    """Pass only history through the forced map click to the new policy."""
    run = Run(
        row["index"],
        int(row["game_seed"]),
        row["actions"][: step - 1],
        [x for x in row["draft"] if x[0] < step - 1],
        [x for x in row["forecasts"] if x["step"] < step - 1],
    )
    episode = run.snapshot()
    mask = episode.observation()["mask"][0]
    if mask.sum() != 1:
        raise ValueError("Ambiguous boss entrance")
    return episode, int(mask.argmax()), run


def guard_prefix(row):
    """Reuse a checked trace until the new rule first keeps a different move."""
    variant = {"double": "guarded", "guarded": "no_tiebreak"}[row["variant"]]
    forecasts = []
    for entry in row["forecasts"]:
        if variant == "guarded":
            keep_actor = entry["turn"] and any(sample[0] for sample in entry["results"][0])
        else:
            keep_actor = (
                entry["floor"] == 50 and entry["pick"] and change_reason(entry) == "resources"
            )
        if not keep_actor:
            forecasts.append(entry)
            continue
        guarded = dict(entry, pick=0)
        decisions = tuple(entry["choices"])
        point = entry["floor"], entry["turn"]
        size = Decision(*point, decisions, entry["hp_sensitive"]).screen_size(row["trials"])
        screen = entry["results"][0][:size]
        # Discard alternatives that the guarded screen would never have tried.
        if variant == "guarded" and any(sample[0] for sample in screen):
            guarded["results"] = [screen, *([] for _ in decisions[1:])]
        forecasts.append(guarded)
        if entry["pick"]:
            step = entry["step"]
            run = Run(
                row["index"],
                int(row["game_seed"]),
                row["actions"][:step],
                [x for x in row["draft"] if x[0] < step],
                forecasts,
                previous=point,
            )
            return run.snapshot(), decisions[0], run
    return dict(row, variant=variant, forecasts=forecasts)


@torch.inference_mode()
def play_block(parents, traces, variant):
    """Reuse matching decisions when comparing horizons on the same starts."""
    floor = 51 if variant == "split" else 50
    runner = Runner(Pilot(DEFAULT_BATCH, variant), TRIALS)
    rows = []
    for row, trace in zip(parents, traces, strict=True):
        if (row["variant"], variant) in (("double", "guarded"), ("guarded", "no_tiebreak")):
            branch = guard_prefix(row)
            if isinstance(branch, dict):
                rows.append(branch)
            else:
                runner.ready.append(branch)
            continue
        if floor not in trace:
            rows.append(dict(row, variant=variant))
            continue
        runner.ready.append(checkpoint(row, trace[floor]["step"]))
    for row in runner.play([]):
        row.update(
            variant=variant, swap=False, seed=parents[0]["seed"], split="eval", trials=TRIALS
        )
        rows.append(row)
        if len(rows) % 64 == 0:
            print(variant, len(rows), "of", len(parents), "decisions", runner.steps, flush=True)
    return sorted(rows, key=lambda r: r["index"])


def checked_block(parents, traces, variant, path):
    """Resume from a complete block only if all seeds and pre-boss actions agree."""
    floor = 51 if variant == "split" else 50
    rows = list(read(path)) if path.exists() else play_block(parents, traces, variant)
    for old, trace, row in zip(parents, traces, rows, strict=True):
        if validate(row, old["seed"], old["index"]) != (variant, False, TRIALS):
            raise ValueError("Mismatched boss policy")
        step = trace[floor]["step"] if floor in trace else len(old["actions"])
        if (
            row["actions"][:step] != old["actions"][:step]
            or row["draft"] != old["draft"]
            or [e for e in row["forecasts"] if e["step"] < step]
            != [e for e in old["forecasts"] if e["step"] < step]
        ):
            raise ValueError("Changed actions before boss search")
    for i in range(0, len(rows), 96):
        replay(rows[i : i + 96], Counter())
    if not path.exists():
        write_rows(path, rows)
    return rows


def seed_text(value):
    n = int(value)
    if not 0 <= n < 2**64:
        raise ValueError("Invalid game seed")
    digits = ""
    while n:
        n, k = divmod(n, len(ALPHABET))
        digits = ALPHABET[k] + digits
    return digits or "0"


def change_reason(event):
    """Classify a guarded intervention using only the samples at that decision."""
    if event["floor"] == 51:
        return "second"
    base = event["results"][0]
    chosen = event["results"][event["pick"]]
    if sum(v[0] for v in chosen) > sum(v[0] for v in base):
        return "both"
    if sum(v[3] > 0 for v in chosen) > sum(v[3] > 0 for v in base):
        return "first"
    return "resources"


def search_cost(rows, floor):
    events = [e for r in rows for e in r["forecasts"] if e["floor"] == floor and e["turn"]]
    counts = {
        "decisions": len(events),
        "changed": sum(e["pick"] != 0 for e in events),
        "actor_only": sum(not e["results"][1] for e in events),
        "budget": sum(TRIALS * len(e["choices"]) for e in events),
        "samples": sum(len(line) for e in events for line in e["results"]),
    }
    if floor == 50 and rows[0]["variant"] in DOUBLE_MODES:
        reasons = {"both": 0, "first": 0, "resources": 0}
        for event in events:
            if event["pick"]:
                reasons[change_reason(event)] += 1
        counts["changed_for"] = reasons
    return counts


def common_entries(baseline, candidate):
    """Compare reserves only when the same start reached 51 under both policies."""
    pairs = [
        (a[51], b[51]) for a, b in zip(baseline, candidate, strict=True) if 51 in a and 51 in b
    ]
    return {
        "starts": len(pairs),
        "hp_change": sum(b["hp"] - a["hp"] for a, b in pairs),
        "potions_change": sum(b["potions"] - a["potions"] for a, b in pairs),
    }


def summarize(rows, traces, start, games):
    """The other starts all lost before the first boss, common to every arm."""
    scores = np.zeros((games, len(STAGES)), dtype=bool)
    for row, trace in zip(rows, traces, strict=True):
        i = row["index"] - start
        if not 0 <= i < games or scores[i, 0] or row["floor"] < 50:
            raise ValueError("Unexpected or duplicate boss start")
        if (51 in trace) != (row["floor"] >= 51):
            raise ValueError("Inconsistent second boss resources")
        scores[i] = [*(row["floor"] >= f for f in FLOORS), row["heart_killed"]]
    entries = [t[51] for t in traces if 51 in t]
    return {
        "variant": rows[0]["variant"],
        "counts": dict(zip(STAGES, scores.sum(0).tolist(), strict=True)),
        "wins": [r["index"] for r in rows if r["heart_killed"]],
        "entry_totals": {k: sum(t[k] for t in entries) for k in ("hp", "potions")},
        "search": {str(f): search_cost(rows, f) for f in (50, 51)},
    }, scores


def write_entries(path, rows, traces):
    """Leave missing entries blank. A real zero potions is different from dying on 50."""
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    fields = ("boss", "hp", "potions")
    out.writerow(
        [
            "index",
            "seed",
            *(k + "50" for k in fields),
            *(f"{name}_{k}51" for name in traces for k in fields),
        ]
    )
    for i, row in enumerate(rows):
        first = traces["combined"][i][50]
        out.writerow(
            [
                row["index"],
                seed_text(row["game_seed"]),
                *(first[k] for k in fields),
                *(ts[i].get(51, {}).get(k, "") for ts in traces.values() for k in fields),
            ]
        )
    path.write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))


def evaluate(panel, output):
    seed, start, games, parents = load_panel(panel)
    schema = Runs(1, 2026, character="silent").schema
    arms, results, winners = {}, {}, []
    records = {"combined": parents}
    traces = {"combined": [observe_boss(schema, r) for r in parents]}
    # The last cohort is reserved for the fixed guarded policy vs combined.
    variants = ("guarded",) if panel == "fresh" else BOSS_FLOORS
    for variant in variants:
        source = "combined"
        if variant == "split":
            source = "first"
        elif variant == "guarded" and "double" in records:
            source = "double"
        elif variant == "no_tiebreak":
            source = "guarded"
        rows = []
        for i in range(0, len(parents), BLOCK):
            span = slice(i, i + BLOCK)
            path = output / variant / f"{i:05d}.jsonl.gz"
            rows.extend(checked_block(records[source][span], traces[source][span], variant, path))
            print(variant, "verified", len(rows), "of", len(parents), flush=True)
        records[variant] = rows
        traces[variant] = [
            trace
            if variant == "split" or r["actions"] == old["actions"]
            else observe_boss(schema, r)
            for r, old, trace in zip(rows, records[source], traces[source], strict=True)
        ]
    for name, rows in records.items():
        arms[name], results[name] = summarize(rows, traces[name], start, games)
        if name != "combined":
            arms[name]["common_with_combined"] = common_entries(traces["combined"], traces[name])
        winners.extend(r for r in rows if r["heart_killed"])
        print(name, arms[name]["counts"], flush=True)
    save_report(output, seed, start, games, arms, results, winners, metrics=STAGES)
    write_entries(output / "entries.csv.gz", parents, traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("evaluation", "validation", "fresh"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/silent-double"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.panel, args.output_dir / args.panel)


if __name__ == "__main__":
    main()
