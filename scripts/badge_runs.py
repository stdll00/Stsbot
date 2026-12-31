"""Play the badge policies of Ironclad, Defect and Watcher on the same fresh A20H starts.

Finished runs are kept, so the same command continues after an interruption. The Silent needs
engine 2.0.0 and is played by scripts/silent_transfer.py on the same seed group.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from sts_env import eval_seed

from scripts import deep_battles
from scripts.model_versions import MODELS, check_versions
from scripts.play_browser import play as play_release
from stsbot.a20 import heart

MASTER = 5204917
EPISODES = 2048
HEROES = ("ironclad", "defect", "watcher")
TEACHER = Path("runs/a20/teacher")
release = None


def play(task):
    global release
    hero, master, indices = task
    torch.set_num_threads(1)
    if hero != "ironclad":
        return deep_battles.play((hero, "deep", master, indices))
    path = MODELS[hero]
    if release is None:
        heart._init(TEACHER, path, hero)
        release = check_versions()["models"][hero]
    rows = []
    for index in indices:
        seed = int(eval_seed(master, index))
        result, moves = play_release(seed, release, None, None, hero)
        rows.append(
            {
                "character": hero,
                "strategy": f"browser-{release['version']}",
                "seed": master,
                "index": index,
                "game_seed": seed,
                **{k: v for k, v in result.items() if k not in ("version", "searches", "changes")},
                "actions": [action for _, action in moves],
                "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return rows


def load(path, hero, master, episodes):
    if not path.exists():
        return {}
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):  # A line cut short by an interruption.
        data = data[: data.rfind(b"\n") + 1]
        path.write_bytes(data)
    rows = [json.loads(line) for line in data.splitlines()]
    done = {r["index"]: r for r in rows}
    if len(done) != len(rows) or not done.keys() <= set(range(episodes)):
        raise ValueError(f"Duplicate or unexpected indices in {path}")
    if any((r["character"], r["seed"]) != (hero, master) for r in rows):
        raise ValueError(f"{path} holds another seed group")
    return done


def shard(value):
    part, total = map(int, value.split("/"))
    if not 0 <= part < total:
        raise ValueError
    return part, total


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--master", type=int, default=MASTER)
    cli.add_argument("--episodes", type=int, default=EPISODES)
    cli.add_argument("--workers", type=int, default=11)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--shard", type=shard, default=(0, 1), help="Play only part I/N, from 0")
    cli.add_argument("--skip", type=Path, help="JSON lists of starts already played elsewhere")
    args = cli.parse_args()
    part, total = args.shard
    skip = json.loads(args.skip.read_text(encoding="utf8")) if args.skip else {}
    args.folder.mkdir(parents=True, exist_ok=True)
    heart.prepare(TEACHER, "ironclad")
    tasks, counts, files = [], {}, {}
    for order, hero in enumerate(HEROES):
        path = args.folder / f"{hero}.jsonl"
        done = load(path, hero, args.master, args.episodes)
        played = done.keys() | set(skip.get(hero, []))
        missing = [i for i in range(args.episodes) if i not in skip.get(hero, [])]
        todo = [i for i in missing[part::total] if i not in played]
        chunks = [todo[k : k + args.batch] for k in range(0, len(todo), args.batch)]
        tasks += [(k / len(chunks), order, hero, c) for k, c in enumerate(chunks)]
        counts[hero] = [len(done), sum(r["heart_killed"] for r in done.values())]
        files[hero] = path.open("a", encoding="utf8", newline="\n")
    # Interleave the characters so that all of them advance together.
    tasks.sort(key=lambda t: t[:2])
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(play, (hero, args.master, c)) for _, _, hero, c in tasks]
        for job in as_completed(jobs):
            rows = job.result()
            hero = rows[0]["character"]
            files[hero].writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
            files[hero].flush()
            counts[hero][0] += len(rows)
            counts[hero][1] += sum(r["heart_killed"] for r in rows)
            print(" ".join(f"{h} {n}/{args.episodes} ({w})" for h, (n, w) in counts.items()))


if __name__ == "__main__":
    main()
