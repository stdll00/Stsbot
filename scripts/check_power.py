"""Audit the v1.14 matched trials and reconstruct the Heart demonstrations."""

import argparse
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import EVAL_BIT, eval_seed, replay_games

from scripts import seed_audit
from scripts.check_routes import BOSS, DECK
from scripts.model_versions import check_versions, power_release
from scripts.play_browser import parse_seed, play
from scripts.seed_pages import bundle_students
from stsbot.a20.deck_power import DeckPower
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.review import V
from stsbot.a20.tactics import SOURCE, VERB

ROOT = Path("experiments/power-v1.14")
DISPLAY = Path("web/power-cases.json")
HEROES = ("silent", "watcher")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def entrance(hero, seed, at):
    if hero == "watcher":
        path = DECK / "training.jsonl.gz"
    else:
        path = Path("experiments/browser-v1.8/prior.jsonl.gz")
    original = next(r for r in seed_audit.read_rows(path) if int(r["seed"]) == seed)
    if hero == "watcher":
        moves = original["prefix"] + original["branches"]["deck"]
    else:
        if original["hero"] != hero:
            raise ValueError("Wrong character")
        moves = original["actions"][0]
    return moves[:at]


def card(row):
    return V["card"][row[0]] + ("+" if row[4] else "")


def position(state, cards, potions):
    return (int(state[61]), DeckPower.position(cards), potions.tobytes())


def repeated_moves(turn):
    """Yield non-overlapping stretches of two or more damaging laps, shortest period first."""
    consumed = 0
    for i, (start, move, hp, energy, boss) in enumerate(turn):
        if i < consumed or not move:
            continue
        for width in range(1, (len(turn) - i - 1) // 2 + 1):
            if not turn[i + width - 1][1]:
                break
            mid, end = turn[i + width], turn[i + 2 * width]
            if (
                start == mid[0] == end[0]
                and hp <= mid[2] <= end[2]
                and energy <= mid[3] <= end[3]
                and boss > mid[4] > end[4]
                and all(turn[k][1] == turn[k + width][1] for k in range(i, i + width))
            ):
                consumed = i + 2 * width
                while consumed + width < len(turn):
                    after = turn[consumed + width]
                    if (
                        after[0] != start
                        or after[2] < end[2]
                        or after[3] < end[3]
                        or after[4] >= end[4]
                        or any(turn[i + k][1] != turn[consumed + k][1] for k in range(width))
                    ):
                        break
                    consumed += width
                    end = after
                yield i, width, (consumed - i) // width
                break


def sustained(turn):
    return next(repeated_moves(turn), None) is not None


def history(hero):
    if hero == "watcher":
        for row in seed_audit.read_rows(DECK / "training.jsonl.gz"):
            yield row["seed"], row["prefix"] + row["branches"]["deck"]
    else:
        for row in seed_audit.read_rows(Path("experiments/browser-v1.8/prior.jsonl.gz")):
            if row["hero"] == hero:
                yield row["seed"], row["actions"][0]


def breakdown(hero, runs, entrances=None, *, cycles=None, decks=None):
    """Descriptive counts only. Never feed results or future draws into the policy."""
    schema = Runs(1, 0, character=hero).schema
    stats = {key: [0, 0] for key in ("all", "hp50", "ready", "active", "hp50Ready")}
    for seed, actions in runs:
        n = len(actions)
        tables = ["mask", "scalars", "cards", "powers", "monsters", "potions", "relics"]
        obs = schema.alloc_rows(n, tables=tables)
        result = replay_games(
            config_for(hero),
            [int(seed)],
            np.asarray(actions, np.int32),
            [0, n],
            None,
            obs,
            num_threads=1,
        )
        if result["status"][0] or not result["terminated"][0] or result["t"][0] != n:
            raise ValueError("Invalid archived run")
        states, cards = obs["scalars"], obs["cards"]
        fight = np.flatnonzero(states[:, 3] == 56)
        if not len(fight):
            continue
        first = fight[0]
        if entrances is not None:
            entrances[int(seed)] = actions[:first], int(states[first, 4])
        if states[fight, 31].any():
            raise ValueError("Incomplete Heart observations")
        loc = schema.code("loc", "DECK")
        last = np.flatnonzero((cards[:first, :, 1] == loc).any(axis=1))[-1]
        deck = {card(c): int(c[3]) for c in cards[last] if c[1] == loc}
        relics = [V["relic"][r[0]] for r in obs["relics"][last] if r[0]]
        if hero == "watcher":
            ready = DeckPower.evaluate(hero, deck, relics).get("calm", 0) > 0
            turns = {}
            for i in fight:
                state, action = states[i], actions[i]
                key = position(state, cards[i], obs["potions"][i])
                play = card(cards[i, SOURCE[action]]) if VERB[action] == "PLAY" else ""
                turns.setdefault(state[9], []).append(
                    (key, play, state[4], state[7], obs["monsters"][i, 0, 3])
                )
            active = any(sustained(turn) for turn in turns.values())
            if active and cycles is not None:
                for number, turn in turns.items():
                    indices = fight[states[fight, 9] == number]
                    for at, width, laps in repeated_moves(turn):
                        begin, finish = indices[at], indices[at + width * laps]
                        cycles.append(
                            {
                                "seed": str(seed),
                                "turn": int(number),
                                "firstAction": int(begin + 1),
                                "cards": [x[1] for x in turn[at : at + width]],
                                "laps": laps,
                                "hp": states[[begin, finish], 4].tolist(),
                                "block": states[[begin, finish], 6].tolist(),
                                "energy": states[[begin, finish], 7].tolist(),
                                "heart": obs["monsters"][[begin, finish], 0, 3].tolist(),
                            }
                        )
        else:
            ready = deck.get("After Image", 0) + deck.get("After Image+", 0) >= 2
            image = V["power"].index("After Image")
            active = any(DeckPower.amount(obs["powers"][i], image) >= 2 for i in fight)
        high = states[first, 4] >= 50
        win = result["outcome"][0] == schema.code("outcome", "VICTORY")
        if decks is not None:
            decks.append((seed, deck, int(states[first, 4]), bool(win)))
        for key, present in zip(stats, (True, high, ready, active, high and ready), strict=True):
            if present:
                stats[key][0] += 1
                stats[key][1] += int(win)
    return stats


def rematches(hero, entrances):
    """Replay both policies' recorded actions starting with identical Heart positions."""
    examples = {int(r["seed"]): r["moves"] for r in read(ROOT / "demos.json") if r["hero"] == hero}
    runs = []
    for pair in seed_audit.read_rows(ROOT / "fights.jsonl.gz"):
        if pair["hero"] != hero:
            continue
        seed = int(pair["seed"])
        prefix, hp = entrances.pop(seed)
        before, after = pair["actions"]
        wins = pair["hearts"]
        if (
            pair["at"] != len(prefix)
            or pair["start_hp"] != hp
            or before == after
            or (seed in examples and examples.pop(seed) != (after or before))
        ):
            raise ValueError("Incorrect matched Heart fight")
        runs.append(
            {
                **pair,
                "panel": "heart",
                "index": len(runs),
                "actions": [prefix + before, None if after is None else prefix + after],
                "floors": [56 + win for win in wins],
            }
        )
    if entrances or examples:
        raise ValueError("Missing matched Heart fights")
    seed_audit.replay(runs, shared_until={hero: 56})
    result = summary(runs)
    active = []
    for side in (0, 1):
        entries = ((r["seed"], r["actions"][side] or r["actions"][0]) for r in runs)
        active.append(breakdown(hero, entries)["active"])
    return {
        "starts": result["starts"],
        "active": active,
        "changed": result["changed"],
        "wins": result["floors"]["57"],
    }


def evidence(hero, panels):
    fresh = (
        (r["seed"], r["actions"][1] or r["actions"][0])
        for group in ("draw1", "draw2")
        for r in panels[group]
        if r["floors"][1] >= 56
    )
    entrances = {}
    archive = breakdown(hero, history(hero), entrances)
    return {
        "history": archive,
        "fresh": breakdown(hero, fresh),
        "rematch": rematches(hero, entrances),
    }


def demonstration(example):
    """Start at Neow and verify every move before exposing any replay measurements."""
    hero, seed = example["hero"], int(example["seed"])
    if parse_seed(example["code"]) != seed:
        raise ValueError("Wrong seed code")
    g = Runs(1, 0, [seed], character=hero)
    deck, relics = {}, []
    for action in entrance(hero, seed, example["at"]):
        obs = g.observe()
        if obs["scalars"][0, 3] >= 56 or not obs["mask"][0, action]:
            raise ValueError("Invalid Heart prefix")
        if not obs["scalars"][0, 9]:
            cards = obs["cards"][0]
            rows = cards[cards[:, 1] == g.schema.code("loc", "DECK")]
            if len(rows):
                deck = {card(c): int(c[3]) for c in rows}
                relics = [V["relic"][r[0]] for r in obs["relics"][0] if r[0]]
        if g.step([action])["terminated"][0]:
            raise ValueError("Run ended before the Heart")
    frames, positions = [], {}
    for i, action in enumerate(example["moves"]):
        obs = {k: v[0] for k, v in g.observe().items()}
        s = obs["scalars"]
        enemy = obs["monsters"][0]
        if (
            s[3] != 56
            or V["monster"][enemy[0]] != "CorruptHeart"
            or not 0 <= action < len(obs["mask"])
            or not obs["mask"][action]
            or s[31]
        ):
            raise ValueError("Missing Heart or invalid demonstration action")
        # Only equality within this trace matters. Preserve multiplicities, costs,
        # stance, potions and zone membership without revealing any draw order.
        signature = position(s, obs["cards"], obs["potions"])
        pos = positions.setdefault(signature, len(positions))
        played = card(obs["cards"][SOURCE[action]]) if VERB[action] == "PLAY" else ""
        frames.append(
            {
                "turn": int(s[9]),
                "hp": int(s[4]),
                "block": int(s[6]),
                "energy": int(s[7]),
                "boss": int(enemy[3]),
                "image": DeckPower.amount(obs["powers"], V["power"].index("After Image")),
                "beat": DeckPower.amount(obs["powers"], V["power"].index("BeatOfDeath"), 1),
                "position": pos,
                "play": played,
            }
        )
        if bool(g.step([action])["terminated"][0]) != (i + 1 == len(example["moves"])):
            raise ValueError("Incomplete Heart fight")
    stats = g.result(0)
    if (
        not frames
        or not deck
        or stats["illegal_actions"]
        or stats["hp"] != example["hp"]
        or bool(stats["heart_killed"]) != example["win"]
    ):
        raise ValueError("Wrong example result")
    return {
        "code": example["code"],
        "hero": hero,
        "win": example["win"],
        "hp": example["hp"],
        "deck": deck,
        "relics": relics,
        "frames": frames,
    }


def demos():
    pairs = {r["seed"]: r for r in seed_audit.read_rows(ROOT / "fights.jsonl.gz")}
    cases = []
    for row in read(ROOT / "demos.json"):
        pair = pairs[row["seed"]]
        previous = demonstration(
            {
                **row,
                "moves": pair["actions"][0],
                "hp": pair["hp"][0],
                "win": bool(pair["hearts"][0]),
            }
        )
        case = demonstration(row)
        case["previous"] = {
            "hp": previous["hp"],
            "win": previous["win"],
            "turns": previous["frames"][-1]["turn"],
        }
        cases.append(case)
    return cases


def infer_demos(info):
    """Regenerate the decisions, without using the archived Heart actions as inputs."""
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        bundle_students(out)
        load = runpy.run_path(str(out / "policy.py"))["load_policy"]
        for row in read(ROOT / "demos.json"):
            hero, seed = row["hero"], int(row["seed"])
            prefix = entrance(hero, seed, row["at"])
            _, moves = play(
                seed, power_release(info, hero), out, load, hero, prefix=prefix, start_floor=56
            )
            if [m for _, m in moves[len(prefix) :]] != row["moves"]:
                raise ValueError("Different Heart decisions for " + row["code"])
            print("Reproduced", row["code"], len(row["moves"]), flush=True)


def summary(rows):
    counts = {}
    for floor in (34, 50, 55, 56, 57):
        before, after = (np.array([r["floors"] for r in rows]) >= floor).T
        counts[str(floor)] = [
            int(x.sum()) for x in (before, after, after & ~before, before & ~after)
        ]
    return {
        "starts": len(rows),
        "changed": sum(r["actions"][1] is not None for r in rows),
        "floors": counts,
    }


def report(groups):
    a, b = groups["draw1"], groups["draw2"]
    return {
        "combined": summary(a + b),
        "draws": [summary(a), summary(b)],
        "fixed": summary(groups["fixed"]),
    }


def verify_draws(plans):
    """The two characters share a control draw. No draw may reuse an earlier evaluation."""
    from scripts.check_double import draw_seeds

    old = Path("experiments/double-boss")
    history = read(old / "draws.json")
    specs = [
        history,
        read(old / "confirm.json"),
        *[
            read(d / "plan.json")
            for d in (
                Path("experiments/search-v1.10"),
                Path("experiments/supplies-v1.11"),
                DECK,
                BOSS,
            )
        ],
        *plans,
    ]
    masters = {
        f"{i}_{name}": value
        for i, obj in enumerate(specs)
        for name, value in obj["masters"].items()
    }
    # Include the complete earlier 4096-start draws, not just their first quarter.
    draw_seeds(masters, 4096, history["previous_draws"])


def records(path, plan):
    baseline = plan["baseline"]
    expected = {"silent": "v1.10", "watcher": "v1.13"}
    if (
        plan["version"] != "v1.14"
        or plan["count"] != 1024
        or list(plan["masters"]) != ["draw1", "draw2"]
        or any(baseline[h] != expected[h] for h in baseline)
    ):
        raise ValueError("Unexpected trial protocol")
    groups = {h: {k: [] for k in ("fixed", "draw1", "draw2")} for h in baseline}
    fixed = {}
    for hero in baseline:
        source, size = ("search-v1.10", 768) if hero == "silent" else ("boss-v1.13", 1024)
        if plan["fixed"][hero] != {"source": source, "panel": "draw1", "count": size}:
            raise ValueError("Inconsistent fixed panel")
        previous = Path("experiments") / source / "rows.jsonl.gz"
        fixed[hero] = [
            r
            for r in seed_audit.read_rows(previous)
            if r["hero"] == hero and r["panel"] == "draw1" and r["index"] < size
        ]
        if len(fixed[hero]) != size:
            raise ValueError("Missing fixed control")
    for row in seed_audit.read_rows(path):
        panel, h, index, seed = seed_audit.row_key(row)
        group = groups[h][panel]
        if panel == "fixed":
            old = fixed[h][index]
            if (
                seed != int(old["seed"])
                or row["actions"][0] != (old["actions"][1] or old["actions"][0])
                or row["floors"][0] != old["floors"][1]
            ):
                raise ValueError("Changed the fixed control")
        elif seed != eval_seed(plan["masters"][panel], index):
            raise ValueError("Unexpected random seed")
        first, second = row["actions"]
        if (
            not seed & EVAL_BIT
            or index != len(group)
            or not first
            or first == second
            or row["hearts"] != [int(f == 57) for f in row["floors"]]
            or (second is None and row["floors"][0] != row["floors"][1])
        ):
            raise ValueError("Invalid paired trial record")
        group.append(row)
    for h, panels in groups.items():
        if [len(g) for g in panels.values()] != [len(fixed[h]), 1024, 1024]:
            raise ValueError("Incomplete evaluation")
    return groups


def verify_examples(spec, groups, hero):
    from scripts.check_routes import examples

    available = {int(r["seed"]): r for group in groups.values() for r in group}
    for seed, (version, before, after) in examples(spec, hero=hero).items():
        if version != spec["from"] or available[seed]["actions"] != [before, after]:
            raise ValueError("Browser comparison differs from recorded policy")


def verify(info, full=False):
    plans = [read(ROOT / f) for f in ("plan.json", "conditional.json")]
    verify_draws(plans)
    initial, limited = [
        records(ROOT / name, plan)
        for plan, name in zip(plans, ("rows.jsonl.gz", "conditional.jsonl.gz"), strict=True)
    ]
    if set(initial) != set(HEROES) or set(limited) != {"watcher"}:
        raise ValueError("Missing experiment")
    for hero, panels in (("silent", initial["silent"]), ("watcher", limited["watcher"])):
        spec = info["powerTrial"][hero]
        if spec["report"] != report(panels):
            raise ValueError("Incorrect deck power report")
        if spec["evidence"] != evidence(hero, panels):
            raise ValueError("Incorrect Heart breakdown")
        verify_examples(spec, panels, hero)
    if info["powerTrial"]["watcher"]["broad"] != report(initial["watcher"]):
        raise ValueError("Missing exploratory results")
    if demos() != read(DISPLAY):
        raise ValueError("Stale Heart cases")
    if full:
        for data in (initial, limited):
            for hero, panels in data.items():
                for name, rows in panels.items():
                    seed_audit.replay(rows)
                    print("Replayed", hero, name, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Replay every recorded run from Neow")
    parser.add_argument(
        "--infer", action="store_true", help="Recompute the four demonstration fights"
    )
    args = parser.parse_args()
    info = check_versions()
    verify(info, args.full)
    if args.infer:
        infer_demos(info)
    print("Verified deck power trials and all Heart demonstrations")


if __name__ == "__main__":
    main()
