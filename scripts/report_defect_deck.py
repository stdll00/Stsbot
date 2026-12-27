"""Replay paired runs through Act 3 and report decks, key routes and boss outcomes."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_episodes, replay_games

from scripts.defect_credit import verify
from stsbot.a20.defect_act1 import MONSTERS
from stsbot.a20.defect_boss import BOSSES
from stsbot.a20.defect_deck import FROST
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.student import LAYOUT
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB
from stsbot.a20.turn import POTIONS


def load(path):
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    if not rows:
        raise ValueError("Empty evaluation cohort")
    level, seed = rows[0]["ascension"], rows[0]["seed"]
    if any(
        r["index"] != i
        or r["seed"] != seed
        or r["ascension"] != level
        or r["game_seed"] != eval_seed(seed, i)
        for i, r in enumerate(rows)
    ):
        raise ValueError("Invalid evaluation cohort")
    verify(rows, level, 3)
    schema = Runs(1, 0, character="defect", ascension=level).schema
    s = {c.name: c.offset for c in schema["scalars"].columns}
    boss = schema.code("room_symbol", "BOSS")
    elite = schema.code("room_symbol", "ELITE")
    keys = [s[f"{color}_key"] for color in ("emerald", "ruby", "sapphire")]
    combat = schema.code("decision_kind", "COMBAT_TURN")
    route = schema.code("decision_kind", "MAP")
    deck = schema.code("loc", "DECK")
    results = {}
    counts = Counter()
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        offsets = np.cumsum([0] + [len(r["actions"]) for r in batch])
        obs = schema.alloc_rows(int(offsets[-1]), ("scalars", "mask", "cards"))
        replay_games(
            config_for("defect", ascension=level),
            [r["game_seed"] for r in batch],
            [a for r in batch for a in r["actions"]],
            offsets,
            None,
            obs,
            num_threads=4,
        )
        for i, r in enumerate(batch):
            st = obs["scalars"][offsets[i] : offsets[i + 1]]
            act, kind = st[:, s["act"]], st[:, s["decision_kind"]]
            fight = (kind == combat) & (st[:, s["room_kind"]] == boss)
            first = np.flatnonzero((act == 1) & fight)
            won = bool((act == 2).any())
            if won != r.get("act1_boss_won", False):
                raise ValueError("Act 1 mismatch")
            prefix = r["actions"][: first[-1] + 1] if won else r["actions"]
            result = {
                "Act 1": won,
                "City boss": bool(((act == 2) & fight).any()),
                "Act 2": bool((act == 3).any()),
                "Beyond boss": bool(((act == 3) & fight).any()),
                "Act 3": r["clear"],
            }
            results[level, r["game_seed"]] = (prefix, result)
            counts.update(result)
            for stage in (2, 3):
                entries = np.flatnonzero(act == stage)
                if len(entries):
                    counts[f"Act {stage} starts with green"] += int(
                        st[entries[0], s["emerald_key"]]
                    )
                encounters = np.flatnonzero((act == stage) & fight)
                if len(encounters):
                    name = BOSSES[st[encounters[0], s["act_boss_id"]]]
                    counts[f"{name} starts"] += 1
                    counts[f"{name} act clears"] += int(result[f"Act {stage}"])
                    if stage == 3:
                        first_boss = st[encounters[0]]
                        counts["Beyond boss with all keys"] += int(first_boss[keys].all())
                        counts["Beyond boss HP"] += int(first_boss[s["hp"]])
                        counts["Second boss"] += int((st[encounters, s["floor"]] == 51).any())
            third = (act == 3) & (kind == combat)
            elites = third & (st[:, s["room_kind"]] == elite)
            counts["Beyond elites"] += len(set(st[elites, s["floor"]]))
            counts["Beyond elite defeats"] += int(
                not r["clear"] and elites.any() and st[elites, s["floor"]][-1] == st[-1, s["floor"]]
            )
            for floor in (32, 49):
                snapshots = np.flatnonzero((kind == route) & (st[:, s["floor"]] == floor))
                if not len(snapshots):
                    continue
                j = snapshots[-1]
                cards = obs["cards"][offsets[i] + j]
                names = {CARDS[c[0]] for c in cards[cards[:, 1] == deck]}
                if sum(cards[cards[:, 1] == deck, 3]) != st[j, s["deck_size"]]:
                    raise ValueError("Incomplete deck")
                counts[f"floor {floor}"] += 1
                counts[f"Focus + Frost {floor}"] += int(
                    bool(names.intersection(FROST))
                    and bool(names.intersection(("Defragment", "Biased Cognition")))
                )
    print(path, level, dict(counts), flush=True)
    return results


def compare(before, after, *, routes=False):
    if not before or before.keys() != after.keys():
        raise ValueError("Unpaired seeds")
    delta = Counter()
    for key, (prefix, result) in before.items():
        other, updated = after[key]
        if prefix != other:
            if not routes:
                raise ValueError("Different Act 1 approach")
            delta["Act 1", "changed"] += 1
        for battle, clear in (("City boss", "Act 2"), ("Beyond boss", "Act 3")):
            if result.get(battle) and updated.get(battle):
                delta[battle, "both entered"] += 1
                delta[battle, "before wins"] += int(result[clear])
                delta[battle, "after wins"] += int(updated[clear])
        for label, old in result.items():
            if old != updated[label]:
                delta[label, "lost" if old else "gained"] += 1
    return delta


def combat_action(obs, schema, action):
    """Distinguish the first card, potion and target that the new strategy changed."""
    verb = VERB[action]
    if verb == "PLAY":
        card = obs["cards"][0, SOURCE[action]]
        name = CARDS[card[schema.col("cards", "card_id")]]
        if card[schema.col("cards", "upgrades")]:
            name += "+"
    elif verb == "USE_POTION":
        name = POTIONS[obs["potions"][0, SOURCE[action], schema.col("potions", "potion_id")]]
    else:
        return verb
    target = LAYOUT["tgt_row"][action]
    if target >= 0:
        enemy = MONSTERS[obs["monsters"][0, target, schema.col("monsters", "monster_id")]]
        name += f" at {enemy} ({target + 1})"
    return name


def first_changes(before, after, *, summit=False):
    """Name the new action at the first differing decision on each shared trajectory."""
    changed = []
    for left, right in zip(before, after, strict=True):
        if (left["game_seed"], left["ascension"]) != (right["game_seed"], right["ascension"]):
            raise ValueError("Unpaired seeds")
        if left["actions"] == right["actions"]:
            continue
        step = next(
            (j for j, (a, b) in enumerate(zip(left["actions"], right["actions"])) if a != b), None
        )
        if step is None:
            raise ValueError("Truncated comparison")
        changed.append((left, right, step))
    if not changed:
        return {}
    level = before[0]["ascension"]
    schema = Runs(1, 0, character="defect", ascension=level).schema
    counts = {}
    for start in range(0, len(changed), 64):
        batch = changed[start : start + 64]
        episodes, _ = replay_episodes(
            config_for("defect", ascension=level),
            [r["game_seed"] for r, _, _ in batch],
            [a for r, _, step in batch for a in r["actions"][:step]],
            np.cumsum([0] + [step for _, _, step in batch]),
            None,
            num_threads=4,
        )
        for episode, (left, right, step) in zip(episodes, batch, strict=True):
            if episode is None:
                raise ValueError("Invalid decision prefix")
            obs = episode.observation()
            state = obs["scalars"][0]
            kind = state[schema.col("scalars", "decision_kind")]
            floor = state[schema.col("scalars", "floor")]
            a = right["actions"][step]
            if summit:
                if not (
                    kind == schema.code("decision_kind", "COMBAT_TURN")
                    and state[schema.col("scalars", "room_kind")]
                    == schema.code("room_symbol", "BOSS")
                    and floor == 50
                    and level == 0
                ):
                    raise ValueError(
                        f"Expected first change in the A0 Act 3 boss fight, got floor {floor}"
                    )
                screen = BOSSES[state[schema.col("scalars", "act_boss_id")]]
            elif kind == schema.code("decision_kind", "CARD_REWARD") and floor == 33:
                screen = "City"
            elif (
                kind == schema.code("decision_kind", "SHOP")
                and state[schema.col("scalars", "act")] == 3
            ):
                screen = "Shop"
            else:
                raise ValueError(f"Unexpected first change on floor {floor}")
            name = VERB[a]
            if summit:
                prior = combat_action(obs, schema, left["actions"][step])
                name = f"{prior} -> {combat_action(obs, schema, a)}"
            elif name == "SELECT_CARD":
                name = CARDS[obs["cards"][0, SOURCE[a], 0]]
            elif name == "CHOOSE_OPTION":
                code, item = obs["options"][0, SOURCE[a], :2]
                name = schema.enums["option_kind"][code]
                if name == "SHOP_RELIC":
                    name = RELICS[item]
            row = counts.setdefault(f"{screen} / {name}", [0, 0, 0])
            row[1 + int(left["clear"]) - int(right["clear"])] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--city",
        action="store_true",
        help="check that only the City boss reward or Act 3 shop changes the approach",
    )
    scope.add_argument(
        "--summit",
        action="store_true",
        help="require each changed run to match up to the A0 Act 3 boss fight",
    )
    scope.add_argument(
        "--routes",
        action="store_true",
        help="also allow and count changes before the first boss reward",
    )
    args = parser.parse_args()
    print(compare(load(args.before), load(args.after), routes=args.routes))
    if args.city or args.summit:
        with gzip.open(args.before, "rt") as left, gzip.open(args.after, "rt") as right:
            changes = first_changes(
                list(map(json.loads, left)), list(map(json.loads, right)), summit=args.summit
            )
        print("First change (gained / same / lost)", changes)
