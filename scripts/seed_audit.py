"""Freeze the browser releases, then compare them on fixed and freshly drawn A20H starts."""

import argparse
import gzip
import hashlib
import json
import runpy
import secrets
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import EVAL_BIT, eval_seed

from scripts.model_versions import MODELS, check_versions
from scripts.version_stats import paired_interval, summarize

FIXED = 0x535453424F54
PANELS = ("fixed", "fresh")
SIDES = ("previous", "models")
# Reserve the earlier public comparisons, including the ongoing Silent sweep.
RESERVED = {853971203: 1000000, 351622773: 3072, 351622701: 1024, 351622927: 2048, 2026: 100000}


def draw_master():
    """Exclude already published and local evaluation panels from new draws."""
    root = Path("experiments")
    registered = set(RESERVED)
    for path in (
        root / "generalization-v1.7/plan.json",
        root / "generalization-v1.7/repeats/plan.json",
        root / "browser-v1.8/plan.json",
        root / "double-boss/draws.json",
        root / "double-boss/confirm.json",
        root / "search-v1.10/plan.json",
        root / "supplies-v1.11/plan.json",
        root / "deck-v1.12/plan.json",
        root / "boss-v1.13/plan.json",
        root / "power-v1.14/plan.json",
        root / "power-v1.14/conditional.json",
        root / "stance-v1.15/plan.json",
        root / "stance-v1.15/followup.json",
        root / "box-v1.16/plan.json",
        root / "box-v1.16/early.json",
        root / "box-v1.16/holdout.json",
        root / "box-v1.16/slime.json",
    ):
        data = json.loads(path.read_text(encoding="utf8"))
        masters = data["masters"]
        registered.update(masters.values() if isinstance(masters, dict) else masters)
        registered.update(data.get("previous_draws", {}).values())
        if path.parent.name == "deck-v1.12":
            registered.add(data["development"]["master"])
    training = json.loads((root / "boss-v1.13/training.json").read_text(encoding="utf8"))
    registered.update(training["master"] + i * training["size"] for i in range(training["blocks"]))
    plans = json.loads((root / "search-v1.10/development.json").read_text(encoding="utf8"))
    registered.update(spec["master"] for spec in plans.values())
    while True:
        master = (1 << 61) | secrets.randbits(61)
        if master not in registered:
            return master


def freeze(directory, *, archived=False):
    from scripts.seed_pages import bundle_students
    from stsbot.a20.teacher import MODEL_HASHES, REVISION

    info = check_versions()
    if archived:
        # Use the recorded implementation to reproduce the v1.7 audit byte for byte.
        examples = info["models"]["silent"]["examples"][1:]
        examples[0].pop("to")
        info["models"]["silent"] = {
            **info["previous"]["silent"],
            "example": examples[0]["seed"],
            "examples": examples,
        }
        info["previous"]["silent"] = info["archive"]["silent"][0]
        archive = Path("experiments/generalization-v1.7")
        bundle_students(
            directory, search_source=archive / "search.py", policy_source=archive / "policy.py"
        )
    else:
        bundle_students(directory)
    return {
        **{side: info[side] for side in SIDES},
        "policy": hashlib.sha256(
            (directory / "policy.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "teacher": {"revision": REVISION, **MODEL_HASHES},
    }


def new_plan(releases, students, iron):
    return {
        "format": 1,
        "releases": releases,
        "counts": {h: list(iron if h == "ironclad" else students) for h in MODELS},
        "masters": [FIXED, draw_master()],
    }


def tasks(plan):
    counts = plan["counts"]
    masters = plan["masters"]
    if (
        plan["format"] != 1
        or counts.keys() != MODELS.keys()
        or len(masters) != 2
        or masters[0] != FIXED
        or not 2**61 <= masters[1] < 2**62
        or any(
            len(pair) != 2 or any(type(n) is not int or n < 1 for n in pair)
            for pair in counts.values()
        )
    ):
        raise ValueError("Expected one fixed and one fresh evaluation panel per hero")
    seen = set()
    jobs = []
    for j, (panel, master) in enumerate(zip(PANELS, masters, strict=True)):
        totals = {hero: counts[hero][j] for hero in MODELS}
        size = max(totals.values())
        for i in range(size):
            seed = eval_seed(master, i)
            if seed in seen or not seed & EVAL_BIT:
                raise ValueError("Overlapping or non-evaluation seeds")
            seen.add(seed)
            # Spread the slower Ironclad jobs across workers. Each hero uses a prefix.
            for hero, total in totals.items():
                k = (i * total + size - 1) // size
                if k * size // total == i:
                    jobs.append((panel, hero, k, eval_seed(master, k)))
    if any(eval_seed(master, i) in seen for master, n in RESERVED.items() for i in range(n)):
        raise ValueError("Previously used evaluation seed")
    return jobs


def init_worker(directory, releases, teacher, candidate=None):
    import torch

    global bundle, load_policy, policies, teacher_root, loaded, alternative
    alternative = candidate
    torch.set_num_threads(1)
    bundle, policies, teacher_root = directory, releases, teacher
    load_policy = runpy.run_path(str(directory / "policy.py"))["load_policy"]
    loaded = False


def run_pair(job):
    from scripts.play_browser import play

    global loaded
    _, hero, _, seed = job
    if hero == "ironclad" and not loaded:
        from stsbot.a20 import heart

        heart._init(teacher_root, MODELS[hero], hero)
        loaded = True
    old, new = (policies[side][hero] for side in SIDES)
    current, moves = play(seed, new, bundle, load_policy, hero)
    if alternative is not None and hero != "ironclad":
        # Both students are identical up to the first floor-33 action. The
        # candidate bundle differs only in the frozen boss evaluator.
        candidate = current, moves
        if current["floor"] >= 33:
            prefix = [action for floor, action in moves if floor < 33]
            candidate = play(seed, new, alternative, load_policy, hero, prefix=prefix)
        return matched_row(job, (current, moves), candidate)
    # For these exact releases the first possible difference is the protection
    # override (Ironclad), or the floor-33 boss policy (all other characters).
    unchanged = (
        current["key_assists"] == current["rescues"] == 0
        if hero == "ironclad"
        else current["floor"] < 33
    )
    expected = {"ironclad": "v1.0", "silent": "v1.6", "defect": "v1.2", "watcher": "v1.2"}
    if new["version"] == "v1.7" and old["version"] == expected[hero] and unchanged:
        previous, before = current, moves
    else:
        previous, before = play(seed, old, bundle, load_policy, hero)
    return matched_row(job, (previous, before), (current, moves))


def matched_row(job, old, new):
    panel, hero, index, seed = job
    previous, before = old
    current, moves = new
    return {
        "panel": panel,
        "hero": hero,
        "index": index,
        "seed": str(seed),
        "floors": [previous["floor"], current["floor"]],
        "hearts": [previous["heart_killed"], current["heart_killed"]],
        "actions": [[a for _, a in before], [a for _, a in moves] if before != moves else None],
    }


def row_key(row):
    return row["panel"], row["hero"], row["index"], int(row["seed"])


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def grouped_floors(jobs, rows):
    groups = {}
    for job, row in zip(jobs, rows, strict=True):
        if row_key(row) != job:
            raise ValueError(f"Wrong or incomplete comparison for {job}")
        a, b = row["floors"]
        if not 0 <= a <= 57 or not 0 <= b <= 57 or row["hearts"] != [int(a == 57), int(b == 57)]:
            raise ValueError("Invalid A20H ending")
        groups.setdefault(job[:2], []).append((a, b))
    return groups


def results(plan, rows):
    groups = grouped_floors(tasks(plan), rows)
    return [
        dict(
            summarize(h, [plan["releases"][s][h]["version"] for s in SIDES], np.array(values)),
            panel=p,
        )
        for (p, h), values in groups.items()
    ]


def replay(rows, *, shared_until=None):
    """Check legal moves, complete episodes, final floors and Heart wins without inference."""
    from sts_env import replay_games

    from stsbot.a20.environment import CONFIG, Runs, config_for

    schemas = {h: Runs(1, 0, character=h).schema for h in MODELS}
    for row in rows:
        hero = row["hero"]
        schema = schemas[hero]
        previous, current = row["actions"]
        if current is None and row["floors"][0] != row["floors"][1]:
            raise ValueError("Identical runs have different results")
        for side, actions in enumerate([previous] if current is None else [previous, current]):
            if not actions or len(actions) > CONFIG["decision_cap"]:
                raise ValueError("Incomplete action list")
            moves = np.asarray(actions, dtype=np.int32)
            obs = schema.alloc_rows(len(moves), tables=["scalars", "mask"])
            if (moves < 0).any() or (moves >= obs["mask"].shape[1]).any():
                raise ValueError("Action out of range")
            result = replay_games(
                config_for(hero),
                [int(row["seed"])],
                moves,
                [0, len(moves)],
                None,
                obs,
                num_threads=1,
            )
            if (
                result["status"][0]
                or result["truncated"][0]
                or not result["terminated"][0]
                or result["t"][0] != len(moves)
                or not obs["mask"][np.arange(len(moves)), moves].all()
            ):
                raise ValueError(f"Invalid recording for {row_key(row)}")
            won = result["outcome"][0] == schema.code("outcome", "VICTORY")
            floors = obs["scalars"][:, schema.col("scalars", "floor")]
            if side == 0 and current is not None and shared_until is not None:
                start = np.flatnonzero(floors >= shared_until[hero])
                if not len(start) or previous[: start[0]] != current[: start[0]]:
                    raise ValueError(f"Unexpected early policy change for {row_key(row)}")
            floor = int(floors.max()) + int(won)
            if floor != row["floors"][side] or (floor == 57) != bool(row["hearts"][side]):
                raise ValueError(f"Wrong outcome for {row_key(row)}")


def charts(root):
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    data = results(plan, read_rows(root / "rows.jsonl.gz"))
    for item in data:
        for stage in item["stages"]:
            row = stage["rows"][1]
            # A resample with zero observed changes would misleadingly give [0, 0].
            if item["panel"] == "fresh" and sum(row[1:]) >= 10:
                stage["interval"] = paired_interval(row, item["count"]).round(2).tolist()
    return data


def report(data):
    lines = [
        "## Browser policies on matched A20H seeds",
        "",
        "Each cell shows previous → current. Fresh draws are for monitoring only. Small changes can be noise.",
        "",
        "| Panel | Character | Versions | Seeds | Act III | Floor 50 | Heart kills |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for d in data:
        pairs = [
            " → ".join(str(r[0]) for r in s["rows"])
            for s in d["stages"]
            if s["floor"] in (34, 50, 57)
        ]
        fields = [d["panel"], d["hero"], " → ".join(d["versions"]), str(d["count"]), *pairs]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"


def run_jobs(args, jobs, directory, releases, candidate=None):
    from stsbot.a20.teacher import prepare

    prepare(args.teacher, "ironclad")
    checkpoint = args.out / "pairs.jsonl"
    offset = 0
    with checkpoint.open("a+b" if args.resume else "x+b") as stream:
        stream.seek(0)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            if row_key(json.loads(line)) != jobs[offset]:
                raise ValueError("Unexpected checkpoint row")
            offset += 1
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
            initargs=(directory, releases, args.teacher, candidate),
        ) as pool:
            for i, row in enumerate(pool.map(run_pair, jobs[offset:]), offset + 1):
                stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
                stream.flush()
                if i % 50 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} pairs", flush=True)
    output = args.out / "rows.jsonl.gz"
    temp = args.out / "rows.tmp"
    with (
        checkpoint.open("rb") as src,
        temp.open("wb") as dest,
        gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as gz,
    ):
        shutil.copyfileobj(src, gz)
    grouped_floors(jobs, read_rows(temp))
    replay(read_rows(temp))
    temp.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--students", nargs=2, type=int, metavar=("FIXED", "FRESH"), default=(12, 12)
    )
    parser.add_argument("--iron", nargs=2, type=int, metavar=("FIXED", "FRESH"), default=(2, 2))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument(
        "--resume", action="store_true", help="Reuse an existing plan and checkpoint"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Replay an archived draw without inference"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "plan.json"
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        releases = freeze(directory)
        if args.resume or args.verify:
            plan = json.loads(path.read_text(encoding="utf8"))
            if plan["releases"] != releases:
                releases = freeze(directory, archived=True)
                if plan["releases"] != releases:
                    raise ValueError("Policy changed since the draw")
            if args.verify:
                data = charts(args.out)
                replay(read_rows(args.out / "rows.jsonl.gz"))
                print(report(data))
                return
        else:
            plan = new_plan(releases, args.students, args.iron)
            with path.open("x", encoding="utf8") as stream:
                json.dump(plan, stream, indent=2)
                stream.write("\n")
        jobs = tasks(plan)
        print("Masters", *plan["masters"], "pairs", len(jobs), flush=True)
        output = run_jobs(args, jobs, directory, releases)
        summary = report(results(plan, read_rows(output)))
        print(summary)
        (args.out / "report.md").write_text(summary, encoding="utf8")


if __name__ == "__main__":
    main()
