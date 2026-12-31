"""The fixed boss-fight exam: the same recorded entrances for every policy, each fight played once to its end.

python -m a20train.fights play exam-defect.json.gz --policy runs/x/last.pt --output x.jsonl
python -m a20train.fights compare exam-baseline/keyed.jsonl x.jsonl
"""

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, replay_games, vocab_names
from sts_env.replay import OK, UNFINISHED

from .common import (
    CHARACTERS,
    build,
    device_of,
    dump,
    env_config,
    likeliest,
    load_net,
    load_public,
    make_env,
    masked,
    to_device,
    with_mask,
)
from .snapshots import FLOORS, first_steps

BOSSES = {
    "The Guardian": ("TheGuardian",),
    "Hexaghost": ("Hexaghost",),
    "Slime Boss": ("SlimeBoss",),
    "Automaton": ("BronzeAutomaton",),
    "Collector": ("TheCollector",),
    "Champ": ("Champ",),
    "Awakened One": ("AwakenedOne",),
    "Time Eater": ("TimeEater",),
    "Donu and Deca": ("Donu", "Deca"),
    "Shield and Spear": ("SpireShield", "SpireSpear"),
    "The Heart": ("CorruptHeart",),
}


def read_exam(path, floors=None, limit=None):
    with gzip.open(path, "rt", encoding="utf8") as f:
        record = json.load(f)
    rows = [
        (int(f), int(seed), actions, index)
        for f, starts in record["starts"].items()
        if not floors or int(f) in floors
        for index, (seed, actions) in enumerate(starts[:limit])
    ]
    return record["character"], rows


class Checkpoint:
    """Any network of this package, or a public Apotheosis one (public:silent_sbc3)."""

    def __init__(self, name, env, device, raw=False):
        amp = device.type == "cuda"
        if name.startswith("public:"):
            self.net, self.tables = build("t256", env, amp)
            load_public(self.net, name.removeprefix("public:"))  # only its value head is reset
            self.net.to(device).eval()
        else:
            self.net, self.tables, _ = load_net(name, env, device, amp, raw)
        self.tables, self.device = with_mask(self.tables), device

    @torch.no_grad()
    def pick(self, obs, rows):
        x = to_device(obs, self.tables, rows, self.device)
        return likeliest(masked(self.net(x)[0], x["mask"])).cpu().numpy()


class Stsbot:
    """One of Stsbot's own networks alone (keyed:models/a20/defect/keyed.npz), without rules or look-ahead."""

    def __init__(self, path, env, character):
        root = os.environ.get("STSBOT")
        if root and root not in sys.path:
            sys.path.insert(0, root)
        from stsbot.a20.student import Student

        self.net = Student.load(Path(path), character).eval()
        self.encode = self.net.encoder(env.schema())

    @torch.no_grad()
    def pick(self, obs, rows):
        x = self.encode({k: v[rows] for k, v in obs.items()})
        return x.engine_actions(self.net(x)[0].argmax(1))


def make_policy(name, env, character, device, raw=False):
    if name.startswith("keyed:"):
        return Stsbot(name.removeprefix("keyed:"), env, character)
    return Checkpoint(name, env, device, raw)


def boss_name(monsters, monster_id, names):
    present = {names[m - 1] for m in monsters[:, monster_id] if m > 0}
    for boss, parts in BOSSES.items():
        if present & set(parts):
            return boss
    return "+".join(sorted(present))


def play(starts, policy, character, envs=128, threads=0):
    """The hidden draws are those of the recorded game: no resampling, so policies are compared start by start."""
    config, n = env_config(character), min(envs, len(starts))
    env = make_env(n, 1, character, threads)
    schema, ring, slot = env.schema(), env.alloc_ring(T=2), 0
    env.reset()
    hp, turn = schema.col("scalars", "hp"), schema.col("scalars", "turn")
    won, used = schema.col("events", "combat_won"), schema.col("events", "potions_used")
    stats = {k: schema.col("ep_stats", k) for k in ("heart_killed", "outcome")}
    monster_id, names = schema.col("monsters", "monster_id"), vocab_names()["monster"]
    todo, at, rows = list(range(len(starts)))[::-1], [None] * n, [None] * len(starts)

    def seat(slots):
        """Give every free slot the next start."""
        slots = [i for i in slots if todo][: len(todo)]
        if not slots:
            return
        took = [todo.pop() for _ in slots]
        lengths = [len(starts[j][2]) for j in took]
        flat = np.concatenate([np.asarray(starts[j][2], np.int32) for j in took])
        episodes, check = replay_episodes(
            config,
            [starts[j][1] for j in took],
            flat,
            np.r_[0, np.cumsum(lengths)],
            None,
            num_threads=threads or None,
        )
        for i, j, episode in zip(slots, took, episodes):
            if episode is None:
                raise SystemExit(f"Start {j} does not replay: {check['status']}")
            env.load_episode(i, episode)
            for k, v in episode.observation().items():
                if k in ring:
                    ring[k][slot, i] = v
            floor, seed, actions, index = starts[j]
            at[i] = j
            rows[j] = {
                "floor": floor,
                "index": index,
                "game_seed": str(seed),
                "step": len(actions),
                "boss": boss_name(ring["monsters"][slot, i], monster_id, names),
                "hp": int(ring["scalars"][slot, i, hp]),
                "turns": 0,
                "potions": 0,
            }

    seat(range(n))
    while any(j is not None for j in at):
        busy = np.array([j is not None for j in at])
        obs = {k: ring[k][slot] for k in schema.obs_tables if k in ring}
        actions = obs["mask"].argmax(1).astype(np.int32)
        ask = np.flatnonzero(busy & (obs["mask"].sum(1) > 1))
        if len(ask):
            actions[ask] = policy.pick(obs, ask)
        for i in np.flatnonzero(busy):
            rows[at[i]]["turns"] = max(rows[at[i]]["turns"], int(obs["scalars"][i, turn]))
        slot ^= 1
        env.step(actions, out_slot=slot)
        if ring["error_code"][slot][busy].any():
            raise SystemExit("The engine reported an error")
        over = (ring["terminated"][slot] > 0) | (ring["truncated"][slot] > 0)
        free = []
        for i in np.flatnonzero(busy):
            row, events = rows[at[i]], ring["events"][slot, i]
            row["potions"] += int(events[used])
            killed = over[i] and ring["ep_stats"][slot, i, stats["heart_killed"]] > 0
            if not (events[won] > 0 or over[i]):
                continue
            row["won"] = bool(events[won] > 0 or killed)
            row["hp_left"] = int(ring["scalars"][slot, i, hp]) if row["won"] and not over[i] else 0
            if killed:
                row["hp_left"] = int(ring["ep_stats"][slot, i, schema.col("ep_stats", "hp")])
            row["outcome"] = (
                schema.enums["outcome"][int(ring["ep_stats"][slot, i, stats["outcome"]])]
                if over[i]
                else "WON"
            )
            at[i] = None
            free.append(int(i))
        seat(free)
    return rows


def sign_test(a, b):
    """Two-sided exact McNemar test."""
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def table(rows):
    """Wins by floor and boss."""
    out = {}
    for r in rows:
        for key in ((r["floor"], "all"), (r["floor"], r["boss"])):
            won, n = out.get(key, (0, 0))
            out[key] = won + r["won"], n + 1
    return dict(sorted(out.items(), key=lambda x: (x[0][0], x[0][1] != "all", x[0][1])))


def compare(a, b):
    """Both files must hold the same starts. gained: only b won. lost: only a won."""
    key = lambda r: (r["floor"], r["index"], r["game_seed"])
    a, b = {key(r): r for r in a}, {key(r): r for r in b}
    if a.keys() != b.keys():
        both = a.keys() & b.keys()
        print(f"Only the {len(both)} starts in both files are compared ({len(a)} and {len(b)})")
        a, b = {k: a[k] for k in both}, {k: b[k] for k in both}
    out = defaultdict(lambda: [0, 0, 0, 0, 0])
    for k, x in a.items():
        y = b[k]
        for group in ((k[0], "all"), (k[0], x["boss"])):
            c = out[group]
            c[0] += 1
            c[1] += x["won"]
            c[2] += y["won"]
            c[3] += y["won"] and not x["won"]
            c[4] += x["won"] and not y["won"]
    return {
        g: {
            "starts": c[0],
            "a": c[1],
            "b": c[2],
            "gained": c[3],
            "lost": c[4],
            "p": round(sign_test(c[3], c[4]), 4),
        }
        for g, c in sorted(out.items(), key=lambda x: (x[0][0], x[0][1] != "all", x[0][1]))
    }


def make(sources, root, character, limit, seed=2027):
    """Draw the exam from the listed run records. Returns starts by floor and how each recorded run fared there."""
    config = env_config(character)
    schema = make_env(1, 1, character, 1).schema()
    floor, turn = schema.col("scalars", "floor"), schema.col("scalars", "turn")
    monster_id, names = schema.col("monsters", "monster_id"), vocab_names()["monster"]
    pool = {f: {} for f in FLOORS}
    for name in sources:
        with gzip.open(root / name, "rt", encoding="utf8") as f:
            runs = [json.loads(x) for x in f]
        runs = [r for r in runs if r["floor"] >= 16]
        if any(r.get("character") != character or r.get("ascension") != 20 for r in runs):
            raise SystemExit(f"{name} holds other runs than {character} at Ascension 20")
        for lo in range(0, len(runs), 64):
            part = runs[lo : lo + 64]
            offsets = np.r_[0, np.cumsum([len(r["actions"]) for r in part])]
            flat = np.concatenate([np.asarray(r["actions"], np.int32) for r in part])
            out = schema.alloc_rows(len(flat), ("scalars", "mask", "monsters"))
            check = replay_games(
                config, [int(r["game_seed"]) for r in part], flat, offsets, None, out
            )
            # Our turn cap is higher than Stsbot's, so a run it ended there is still going on here.
            if (
                not np.isin(check["status"], (OK, UNFINISHED)).all()
                or (check["t"] != np.diff(offsets)).any()
            ):
                raise SystemExit(f"{name}: a recorded run does not replay")
            for i, r in enumerate(part):
                s = out["scalars"][offsets[i] : offsets[i + 1]]
                for f, t in first_steps(s[:, floor], s[:, turn]).items():
                    boss = boss_name(out["monsters"][offsets[i] + t], monster_id, names)
                    won = r["floor"] > f or bool(r["heart_killed"])
                    pool[f].setdefault((str(r["game_seed"]), tuple(r["actions"][:t])), (boss, won))
    rng, starts, recorded = random.Random(seed), {}, []
    for f in FLOORS:
        found = sorted(pool[f])
        rng.shuffle(found)
        if len(found) > limit:  # one start per game while there are enough
            seen, first, rest = set(), [], []
            for x in found:
                (rest if x[0] in seen else first).append(x)
                seen.add(x[0])
            found = (first + rest)[:limit]
        starts[f] = [[s, list(a)] for s, a in found]
        for index, (s, a) in enumerate(found):
            boss, won = pool[f][s, a]
            recorded.append(
                {
                    "floor": f,
                    "index": index,
                    "game_seed": s,
                    "step": len(a),
                    "boss": boss,
                    "won": won,
                }
            )
        print(
            f, "candidates", len(pool[f]), "taken", len(found), "games", len({s for s, _ in found})
        )
    return starts, recorded


def show(rows):
    for (f, boss), values in rows.items():
        print(f"{f:3d} {boss:18s}", values if isinstance(values, dict) else "{}/{}".format(*values))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("make", help="draw the exam from Stsbot's run records")
    q.add_argument("sources", type=Path, help="exam-sources.txt")
    q.add_argument("--root", type=Path, default=Path("."), help="the Stsbot checkout")
    q.add_argument("--character", choices=CHARACTERS, default="defect")
    q.add_argument("--limit", type=int, default=300)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--recorded", type=Path, help="also write how the recorded runs fared")
    q = sub.add_parser("play")
    q.add_argument("exam", type=Path)
    q.add_argument(
        "--policy",
        required=True,
        help="a checkpoint, public:silent_sbc3 or keyed:PATH.npz (needs STSBOT)",
    )
    q.add_argument("--raw", action="store_true", help="the last weights in place of their average")
    q.add_argument("--floors", type=int, nargs="+", choices=FLOORS)
    q.add_argument("--limit", type=int, help="only the first starts of every floor")
    q.add_argument("--envs", type=int, default=128)
    q.add_argument("--threads", type=int, default=0)
    q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("compare")
    q.add_argument("a", type=Path)
    q.add_argument("b", type=Path)
    a = p.parse_args()

    if a.command == "compare":
        read = lambda path: [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
        show(compare(read(a.a), read(a.b)))
        return
    if a.output.exists():
        raise SystemExit(f"{a.output} exists")
    if a.command == "make":
        lines = [x.strip() for x in a.sources.read_text(encoding="utf8").splitlines()]
        stop = next((i for i, x in enumerate(lines) if x.startswith("# Not used")), len(lines))
        sources = [x for x in lines[:stop] if x and not x.startswith("#")]
        starts, recorded = make(sources, a.root, a.character, a.limit)
        record = {"character": a.character, "starts": {str(k): v for k, v in starts.items()}}
        with open(a.output, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as f:
            f.write(json.dumps(record, separators=(",", ":")).encode())
        if a.recorded:
            dump(a.recorded, recorded)
        return
    device, begin = device_of(a.device), time.time()
    character, starts = read_exam(a.exam, a.floors, a.limit)
    policy = make_policy(a.policy, make_env(1, 1, character, 1), character, device, a.raw)
    rows = play(starts, policy, character, a.envs, a.threads)
    dump(a.output, rows)
    show(table(rows))
    odd = Counter(r["outcome"] for r in rows) - Counter({"WON": len(rows), "DEATH": len(rows)})
    print({"seconds": round(time.time() - begin), "other endings": dict(odd)})


if __name__ == "__main__":
    main()
