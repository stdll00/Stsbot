"""Inspect Silent low-ascension controls and replay the last Collector decision."""

import json
import runpy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sts_env import replay_episodes, replay_games, vocab_names

from scripts.ascension_replay import LIVE
from scripts.ascension_search import REMOVABLE, controls
from scripts.model_versions import CITY_VALUE, V1_7_MODELS, check_versions, v17_model
from scripts.play_browser import NativeSearch, metadata
from scripts.seed_pages import bundle_students
from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_guide import SilentGuide
from stsbot.a20.student import Encoder
from stsbot.a20.tactics import CARDS, SOURCE, VERB

SUPPORT = {"Acrobatics", "Backflip", "Well Laid Plans", "Calculated Gamble"}
TRACK = SUPPORT | {"PiercingWail", "Noxious Fumes", "Blade Dance"}
CURSES = {*REMOVABLE, "CurseOfTheBell", "Necronomicurse"}


def recheck_collector(row):
    """Compare the cached and fresh search decisions on the exact same final hand."""
    game = Runs(1, 2026, [int(row["game_seed"])], "silent", ascension=row["ascension"])
    bridge = NativeSearch(game)
    release = v17_model(check_versions(), "silent")
    if row["version"] != release["version"]:
        raise ValueError("Collector example requires the recorded policy version")
    floor = game.schema.col("scalars", "floor")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bundle_students(folder)
        load = runpy.run_path(str(folder / "policy.py"))["load_policy"]

        def fresh():
            return load(
                metadata(game),
                "silent",
                folder,
                previous=True,
                search=release["search"],
                advance=bridge.advance,
            )

        original = fresh()
        for action in row["actions"][:-1]:
            obs = {k: v[0] for k, v in game.observe().items()}
            if obs["scalars"][floor] == 33:
                bridge.predict(original, obs)
            game.step([action])
        obs = {k: v[0] for k, v in game.observe().items()}
        result = {}
        for name, policy in (("cached", original), ("fresh", fresh())):
            answer = bridge.predict(policy, obs)
            search = answer["search"]
            choice = search.get("action", np.flatnonzero(obs["mask"])[np.argmax(answer["scores"])])
            result[name] = {"active": bool(search["encounter"]["active"]), "action": int(choice)}
        if result["cached"]["action"] != row["actions"][-1]:
            raise ValueError("The cached policy did not reproduce the recorded final hand")
        return result


def last_moves(game, args, obs, actions):
    episode = replay_episodes(*args, [len(actions) - 1], num_threads=1)[0][0]
    schema = game.schema
    outcomes = []
    for action in np.flatnonzero(obs["mask"][-1]):
        name = str(VERB[action])
        if name == "PLAY":
            name = CARDS[obs["cards"][-1, SOURCE[action], 0]]
        game.env.load_episode(0, episode)
        step = game.step([int(action)])
        outcomes.append(
            {
                "action": int(action),
                "name": name,
                "original": bool(action == actions[-1]),
                "boss_won": int(step["events"][0, schema.col("events", "boss_won")]),
                "death": int(step["events"][0, schema.col("events", "death")]),
            }
        )
    return outcomes


def shops_and_duplicates(schema, obs, actions, counts):
    """Count each shop once, even when the policy makes multiple purchases."""
    shop = schema.code("decision_kind", "SHOP")
    select = schema.code("decision_kind", "DECK_SELECT")
    purge = schema.code("option_kind", "SHOP_PURGE")
    deck = schema.code("loc", "DECK")
    duplicator = vocab_names()["event"].index("Duplicator") + 1
    state = obs["scalars"]
    floors = state[:, schema.col("scalars", "floor")]
    kind = state[:, schema.col("scalars", "decision_kind")]
    eligible, chosen, removable = set(), set(), set()
    for t in np.flatnonzero((floors < 33) & np.isin(kind, [shop, select])):
        cards = obs["cards"][t]
        pick = actions[t]
        if kind[t] == select:
            if (
                state[t, schema.col("scalars", "event_id")] == duplicator
                and VERB[pick] == "SELECT_CARD"
            ):
                counts["duplicator"] += 1
                counts["duplicate_regret"] += int(CARDS[cards[SOURCE[pick], 0]] == "Regret")
            continue
        master = cards[cards[:, 1] == deck]
        if master[:, 3].sum() != state[t, schema.col("scalars", "deck_size")]:
            raise ValueError("Incomplete shop deck")
        curses = {CARDS[c[0]] for c in master} & CURSES
        if not curses:
            continue
        for a in np.flatnonzero(obs["mask"][t]):
            if VERB[a] == "CHOOSE_OPTION" and obs["options"][t, SOURCE[a], 0] == purge:
                eligible.add(floors[t])
                if curses.intersection(REMOVABLE):
                    removable.add(floors[t])
                if pick == a:
                    chosen.add(floors[t])
    counts["shop_purge_available_with_curse"] += len(eligible)
    counts["shop_purge_chosen_with_curse"] += len(chosen)
    counts["shop_purge_available_with_removable"] += len(removable)
    counts["shop_purge_chosen_with_removable"] += len(removable & chosen)


@torch.no_grad()
def inspect(level):
    game = Runs(1, 2026, character="silent", ascension=level)
    schema = game.schema
    s = Encoder(schema, "silent").scalars
    features = TurnFeatures(schema)
    value = TurnValue.load(CITY_VALUE)
    rule = v17_model(check_versions(), "silent")["search"]["city"]
    with np.load(V1_7_MODELS["silent"]) as params:
        _, _, guide = SilentGuide.load(params).selector(schema, s)
    reward = schema.code("decision_kind", "CARD_REWARD")
    combat = schema.code("decision_kind", "COMBAT_TURN")
    elite = schema.code("room_symbol", "ELITE")
    deck = schema.code("loc", "DECK")
    counts = Counter()
    for row in controls(LIVE / f"silent-a{level}.jsonl.gz", "silent", level):
        actions = np.asarray(row["actions"], np.int32)
        n = len(actions)
        obs = schema.alloc_rows(n, ("mask", "options", "relics", *features.tables))
        args = (config_for("silent", ascension=level), [int(row["game_seed"])], actions, [0, n])
        result = replay_games(*args, None, obs, num_threads=1)
        if (
            result["status"][0]
            or result["t"][0] != n
            or not result["terminated"][0]
            or not obs["mask"][np.arange(n), actions].all()
        ):
            raise ValueError(f"Invalid replay at index {row['index']}")
        state = obs["scalars"]
        shops_and_duplicates(schema, obs, actions, counts)
        floors = state[:, s.floor]
        kind = state[:, s.decision_kind]
        for t in np.flatnonzero((kind == reward) & (floors >= 1) & (floors <= 15)):
            legal = np.flatnonzero(obs["mask"][t])
            cards = obs["cards"][t]
            offers = {a: CARDS[cards[SOURCE[a], 0]] for a in legal if VERB[a] == "SELECT_CARD"}
            if not offers:
                continue
            if "SKIP" not in VERB[legal]:
                raise ValueError("Mandatory reward")
            pick = actions[t]
            counts["offers"] += 1
            counts[str(VERB[pick])] += 1
            forced = guide(obs, t)
            if forced is not None and forced != pick:
                raise ValueError("Guide differs from recorded choice")
            source = "policy" if forced is None else "guide"
            counts[source] += 1
            counts[source + "_take"] += int(pick in offers)
            for name in TRACK.intersection(offers.values()):
                counts[name + "_offered"] += 1
                counts[name + "_taken"] += int(offers.get(pick) == name)
        for floor in (33, 50):
            turns = np.flatnonzero((kind == combat) & (floors == floor))
            if not len(turns):
                continue
            t = turns[0]
            counts[f"at_{floor}"] += 1
            lost = row["floor"] == floor
            counts[f"lost_{floor}"] += int(lost)
            if state[t, s.hp] == state[t, s.max_hp]:
                counts[f"full_{floor}"] += 1
                counts[f"lost_full_{floor}"] += int(lost)
            if floor == 33:
                # The browser decides whether to search once, at encounter entry.
                fight = np.flatnonzero((floors == 33) & (state[:, s.turn] > 0))
                x = torch.from_numpy(features(obs, fight))
                scores = value(x).sigmoid()[:, 0].numpy()
                active = (scores >= rule["minimum"]) & (scores < rule["threshold"])
                group = "active" if active[0] else "low" if scores[0] < rule["minimum"] else "high"
                counts[f"city_{group}"] += 1
                counts[f"city_{group}_lost"] += int(lost)
                counts["city_inactive_loss_later_in_range"] += int(
                    lost and not active[0] and active.any()
                )
                if level == 0 and row["index"] == 49:
                    print(json.dumps({"entry": float(scores[0]), "last": float(scores[-1])}))
                # Combat observations can omit the master deck. Use its last visible snapshot.
                visible = (obs["cards"][: t + 1, :, 1] == deck).any(axis=1)
                cards = obs["cards"][np.flatnonzero(visible)[-1]]
                master = cards[cards[:, 1] == deck]
                if master[:, 3].sum() != state[t, s.deck_size]:
                    raise ValueError("Incomplete master deck")
                held = {CARDS[c[0]] for c in master}
                counts["cursed_33"] += int(bool(held & CURSES))
                counts["no_support_33"] += int(not held & SUPPORT)
        if row["act"] == 3 and row["floor"] < 50:
            counts["act3_route_loss"] += 1
            counts["act3_elite_loss"] += int(state[-1, s.room_kind] == elite)
        if level == 0 and row["index"] == 49:
            print(json.dumps(recheck_collector(row)))
            print(json.dumps(last_moves(game, args, obs, actions)))
    return counts


if __name__ == "__main__":
    torch.set_num_threads(1)
    a0, a1 = inspect(0), inspect(1)
    total = a0.copy()
    total.update(a1)
    print(json.dumps({"A0": a0, "A1": a1, "total": total}, indent=2, sort_keys=True))
