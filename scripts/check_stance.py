"""Verify the Watcher v1.15 decision experiment, including its development arms."""

import argparse
from pathlib import Path

import numpy as np
from sts_env import eval_seed, replay_games

from scripts import check_power, seed_audit
from scripts.check_power import card, read
from scripts.check_routes import examples
from scripts.model_versions import check_versions
from stsbot.a20.deck_power import DeckPower
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.review import V
from stsbot.a20.stance_plan import StancePlan
from stsbot.a20.tactics import SOURCE, VERB

ROOT = Path("experiments/stance-v1.15")
HERO = "watcher"
ARMS = ("setup", "trim", "both")
METRICS = ("tookRush", "rush", "balanced", "defense", "engine50", "engine56")
FOLLOWUP = ("guard", "light")


def qualifies(data):
    return all(
        data["floors"][key][1] >= limit
        for key, limit in (("34", 365), ("50", 123), ("55", 10), ("56", 7))
    )


def select_followup(reports):
    """Only try tightening skips if it also keeps enough balanced decks on development."""
    for mode in ("light", "guard"):
        data = reports[mode]
        if qualifies(data) and data["build"]["balanced"][1] >= 10:
            return mode
    return None


def select(reports):
    """Protect early progress and endgame arrivals before ranking the surviving arms."""
    pool = {}
    for name in ARMS:
        data = reports[name]
        city, boss, elite, heart, wins = (data["floors"][str(f)][1] for f in (34, 50, 55, 56, 57))
        if qualifies(data):
            pool[name] = wins, heart, elite, data["build"]["balanced"][1], boss, city
    return max(pool, key=pool.get) if pool else None


def moves(row, name):
    line = row["actions"]
    change = row["branches"].get(name)
    return line[: change["at"]] + change["suffix"] if change else line


class Replay:
    def __init__(self):
        self.schema = Runs(1, 0, character=HERO).schema
        meta = {"v": V, "enums": self.schema.enums}
        self.rules = {k: StancePlan(meta, VERB, SOURCE, k) for k in (*ARMS, *FOLLOWUP)}
        self.pick = np.array([v == "SELECT_CARD" for v in VERB])
        self.source = np.asarray(SOURCE)
        self.screens = [self.schema.code("decision_kind", k) for k in ("CARD_REWARD", "SHOP")]
        self.deck_loc = self.schema.code("loc", "DECK")

    def snapshot(self, obs, pos):
        cards = obs["cards"][pos]
        deck = {}
        for c in cards[cards[:, 1] == self.deck_loc]:
            key = card(c)
            deck[key] = deck.get(key, 0) + int(c[3])
        state = obs["scalars"][pos]
        if state[31] or sum(deck.values()) != state[33]:
            raise ValueError("Incomplete deck at the Act III entrance")
        relics = {V["relic"][r[0]] for r in obs["relics"][pos] if r[0]}
        profile = StancePlan.describe(deck, "VioletLotus" in relics)
        rush = profile["rush"]
        ready = (
            rush
            and profile["balanced"]
            and not relics.intersection({"Snecko Eye", "Velvet Choker"})
        )
        return rush, ready, ready and profile["guard"]

    def matches(self, mode, current, prior, action):
        decision = self.rules[mode].choose(current, prior)
        return decision is not None and decision["action"] == action

    def measure(self, row, name=None, *, sizes=None):
        """Replay from Neow, checking the first different decision on the shared state."""
        actions = np.asarray(moves(row, name), dtype=np.int32)
        count = len(actions)
        obs = self.schema.alloc_rows(
            count, tables=["scalars", "mask", "cards", "relics", "options"]
        )
        if not count or (actions < 0).any() or (actions >= obs["mask"].shape[1]).any():
            raise ValueError("Invalid action id")
        out = replay_games(
            config_for(HERO), [int(row["seed"])], actions, [0, count], None, obs, num_threads=1
        )
        if (
            out["status"][0]
            or not out["terminated"][0]
            or out["truncated"][0]
            or out["t"][0] != count
            or not obs["mask"][np.arange(count), actions].all()
        ):
            raise ValueError("Incomplete or illegal stance run")
        states = obs["scalars"]
        floors = states[:, 3]
        if sizes is not None:
            for floor in (16, 34, 50, 55, 56):
                at = np.flatnonzero(floors == floor)
                if len(at):
                    sizes[str(floor)] = int(states[at[0], 33])
        win = out["outcome"][0] == self.schema.code("outcome", "VICTORY")
        item = row if name is None else row["branches"][name]
        if item["floor"] != int(floors[-1]) + int(win):
            raise ValueError("Wrong stance outcome")
        if name is None:
            for mode, change in row["branches"].items():
                at = change["at"]
                current = {k: x[at] for k, x in obs.items()}
                if floors[at] > 52 or not self.matches(
                    mode, current, int(actions[at]), change["suffix"][0]
                ):
                    raise ValueError("Wrong stance branch")
        add = np.flatnonzero(self.pick[actions] & np.isin(states[:, 0], self.screens))
        acquired = (
            obs["cards"][add, self.source[actions[add]], 0] == V["card"].index("Adaptation")
        ).any()
        metrics = [acquired, False, False, False]
        if item["floor"] >= 34:
            pos = int(np.flatnonzero(floors >= 34)[0])
            if floors[pos] != 34:
                raise ValueError("Missing second boss reward")
            metrics[1:] = self.snapshot(obs, pos)
        for floor in (50, 56):
            ready = False
            if item["floor"] >= floor:
                first = int(np.flatnonzero(floors == floor)[0])
                candidates = np.flatnonzero(
                    (obs["cards"][:first, :, 1] == self.deck_loc).any(axis=1)
                )
                ready = self.snapshot(obs, candidates[-1])[1]
            metrics.append(ready)
        return list(map(int, metrics))


def counts(before, after):
    return [int(v.sum()) for v in (before, after, after & ~before, before & ~after)]


def summarize(rows, name):
    changed = sum(name in r["branches"] for r in rows)
    floors = np.array([[r["floor"], r["branches"].get(name, r)["floor"]] for r in rows])
    values = np.asarray(
        [[r["metrics"], r["branches"].get(name, r)["metrics"]] for r in rows], dtype=bool
    )
    return {
        "starts": len(rows),
        "changed": changed,
        "floors": {str(f): counts(*(floors >= f).T) for f in (34, 50, 55, 56, 57)},
        "build": {key: counts(*values[:, :, i].T) for i, key in enumerate(METRICS)},
    }


def boss_review(rows, side):
    """Post-hoc replay of every candidate, including runs lost to the first boss."""
    schema = Runs(1, 0, character=HERO).schema
    rush = V["power"].index("Adaptation")
    sizes, outside = [], []
    turn = schema.code("decision_kind", "COMBAT_TURN")
    hand = schema.code("loc", "HAND")
    calm = schema.code("stance", "CALM")
    wrath_cards = {"Eruption", "Tantrum"}
    calm_cards = {"Vigilance", "InnerPeace", "FearNoEvil"}
    active = paired = repeated = first_loss = second_loss = 0
    for row in rows:
        item = row["branches"].get(side, row)
        if not item["metrics"][METRICS.index("engine50")]:
            continue
        actions = moves(row, side)
        n = len(actions)
        tables = ["mask", "scalars", "cards", "powers", "monsters", "potions"]
        obs = schema.alloc_rows(n, tables=tables)
        result = replay_games(
            config_for(HERO),
            [int(row["seed"])],
            np.asarray(actions, np.int32),
            [0, n],
            None,
            obs,
            num_threads=1,
        )
        states = obs["scalars"]
        fight = np.flatnonzero(np.isin(states[:, 3], (50, 51)))
        if (
            result["status"][0]
            or not result["terminated"][0]
            or result["t"][0] != n
            or not len(fight)
            or states[fight, 31].any()
        ):
            raise ValueError("Incomplete double boss observations")
        sizes.append(int(states[fight[0], 33]))
        active += any(DeckPower.amount(obs["powers"][i], rush) > 0 for i in fight)
        first_loss += item["floor"] == 50
        second_loss += item["floor"] == 51
        turns = {}
        has_pair = False
        exits = []
        for i in fight:
            state, cards, action = states[i], obs["cards"][i], actions[i]
            key = check_power.position(state, cards, obs["potions"][i])
            play = card(cards[SOURCE[action]]) if VERB[action] == "PLAY" else ""
            if state[0] == turn and DeckPower.amount(obs["powers"][i], rush) > 0:
                names = {V["card"][c[0]] for c in cards[cards[:, 1] == hand]}
                if names & calm_cards and names & wrath_cards:
                    has_pair = True
                if state[61] == calm and play.rstrip("+") in wrath_cards:
                    # Availability of another pair depends on what can be redrawn.
                    # Count cards outside the hand without reading future draw order.
                    exits.append(int(state[13] + state[14]))
            enemies = int(obs["monsters"][i, :, 3].clip(min=0).sum())
            turns.setdefault((state[3], state[9]), []).append(
                (key, play, state[4], state[7], enemies)
            )
        paired += has_pair
        if exits:
            outside.append(min(exits))
        repeated += any(check_power.sustained(t) for t in turns.values())
    return {
        "candidates": len(sizes),
        "size": [min(sizes), max(sizes)] if sizes else [],
        "active": active,
        "paired": paired,
        "exits": len(outside),
        "outside": [min(outside), max(outside)] if outside else [],
        "repeated": repeated,
        "lost50": first_loss,
        "lost51": second_loss,
    }


def report(groups, mode):
    fixed, a, b = groups["fixed"], groups["draw1"], groups["draw2"]
    both = a + b
    heart = []
    for side in (None, mode):
        entries = (
            (r["seed"], moves(r, side)) for r in both if r["branches"].get(side, r)["floor"] >= 56
        )
        heart.append(check_power.breakdown(HERO, entries)["active"])
    return {
        "development": {k: summarize(fixed, k) for k in ARMS},
        "combined": summarize(both, mode),
        "draws": [summarize(a, mode), summarize(b, mode)],
        "cycles": heart,
        "bossReview": [boss_review(both, side) for side in (None, mode)],
    }


def records(plan, full=False, *, followup=False):
    previous = [
        r
        for r in seed_audit.read_rows(check_power.ROOT / "conditional.jsonl.gz")
        if r["panel"] == "fixed"
    ]
    groups = {name: [] for name in ("fixed", *plan["masters"])}
    path = "followup.jsonl.gz" if followup else "trials.jsonl.gz"
    modes = ("setup", plan["mode"]) if followup else (plan["mode"],)
    replay = Replay() if full else None
    for r in seed_audit.read_rows(ROOT / path):
        panel = r["panel"]
        index = len(groups[panel])
        if index != r["index"] or not r["actions"]:
            raise ValueError("Unpaired stance decisions")
        if panel == "fixed":
            base = previous[index]
            if (
                r["seed"] != base["seed"]
                or r["floor"] != base["floors"][1]
                or r["actions"] != (base["actions"][1] or base["actions"][0])
            ):
                raise ValueError("Fixed v1.14 panel changed")
            allowed = FOLLOWUP if followup else ARMS
        else:
            if int(r["seed"]) != eval_seed(plan["masters"][panel], index):
                raise ValueError("Unexpected stance draw")
            allowed = modes
        for name, change in r["branches"].items():
            i = change["at"]
            if (
                name not in allowed
                or not 0 <= i < len(r["actions"])
                or not change["suffix"]
                or r["actions"][i] == change["suffix"][0]
            ):
                raise ValueError("Invalid stance change")
        for name in (None, *r["branches"]):
            item = r if name is None else r["branches"][name]
            flags = item["metrics"]
            if len(flags) != len(METRICS) or set(flags) - {0, 1}:
                raise ValueError("Invalid deck metrics")
            if replay and replay.measure(r, name) != flags:
                raise ValueError("Wrong deck at checkpoint")
        groups[panel].append(r)
        if full and index % 1024 == 1023:
            print("Replayed", panel, index + 1, flush=True)
    if [len(rows) for rows in groups.values()] != [1024, 2048, 2048]:
        raise ValueError("Incomplete stance trial")
    return groups


def followup_summary(rows, mode):
    """Compare v1.14, the published v1.15, and the restricted preference on identical starts."""
    sides = (None, "setup", mode)
    floors = np.array([[r["branches"].get(k, r)["floor"] for k in sides] for r in rows])
    metrics = np.array([[r["branches"].get(k, r)["metrics"] for k in sides] for r in rows])
    changed = sum(moves(r, "setup") != moves(r, mode) for r in rows)
    return {
        "starts": len(rows),
        "changed": changed,
        "floors": {str(f): (floors >= f).sum(axis=0).tolist() for f in (34, 50, 55, 56, 57)},
        "build": {key: metrics[:, :, i].sum(axis=0).tolist() for i, key in enumerate(METRICS)},
        "shifts": {
            str(f): counts(floors[:, 1] >= f, floors[:, 2] >= f)[2:] for f in (50, 55, 56, 57)
        },
    }


def followup_report(groups, mode):
    dev = {name: summarize(groups["fixed"], name) for name in FOLLOWUP}
    if select_followup(dev) != mode:
        raise ValueError("Follow-up did not meet the original progress thresholds")
    a, b = groups["pilot1"], groups["pilot2"]
    return {
        "development": {
            name: [data["floors"][str(f)][1] for f in (34, 50, 55, 56, 57)]
            + [data["build"]["balanced"][1]]
            for name, data in dev.items()
        },
        "combined": followup_summary(a + b, mode),
        "draws": [followup_summary(rows, mode) for rows in (a, b)],
        "bossReview": [boss_review(a + b, k) for k in ("setup", mode)],
    }


def verify(info, full=False):
    spec = info["stanceTrial"][HERO]
    plan = read(ROOT / "plan.json")
    if (
        (plan["version"], plan["baseline"], plan["hero"]) != ("v1.15", "v1.14", HERO)
        or plan["count"] != 2048
        or list(plan["masters"]) != ["draw1", "draw2"]
        or plan["mode"] != spec["mode"]
        or plan["selection"]["arms"] != list(ARMS)
    ):
        raise ValueError("Incorrect stance experiment")
    second = read(ROOT / "followup.json")
    if (
        any(plan[k] != second[k] for k in ("hero", "version", "baseline", "count"))
        or list(second["masters"]) != ["pilot1", "pilot2"]
        or second["selection"]["arms"] != list(FOLLOWUP)
        or second["mode"] != "guard"
    ):
        raise ValueError("Incorrect stance follow-up")
    check_power.verify_draws(
        [
            read(check_power.ROOT / "plan.json"),
            read(check_power.ROOT / "conditional.json"),
            plan,
            second,
        ]
    )
    groups = records(plan, full)
    result = report(groups, plan["mode"])
    if result != spec["report"] or select(result["development"]) != plan["mode"]:
        raise ValueError("Stance results do not match the selection or public report")
    pilot = records(second, full, followup=True)
    if spec["followup"] != followup_report(pilot, second["mode"]):
        raise ValueError("Incorrect follow-up report")
    by_seed = {int(r["seed"]): r for group in groups.values() for r in group}
    for seed, (version, a, b) in examples(spec).items():
        row = by_seed[seed]
        if version != spec["from"] or row["actions"] != a or moves(row, plan["mode"]) != b:
            raise ValueError("Stance comparison differs from the PC recording")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Rebuild every deck metric from Neow")
    verify(check_versions(), parser.parse_args().full)
    print("Verified Watcher development, primary evaluation and independent follow-up")
