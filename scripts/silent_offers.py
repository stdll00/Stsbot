"""Learn the value of alternative Silent offers from paired runs to the end of A0."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_games, train_seed, vocab_names
from sts_env._native import EnvEpisode

from scripts.silent_ascent import A0_PRESETS, Choices
from scripts.silent_battles import BattleStudent, training_runs
from scripts.silent_credit_train import Simulator, siblings, simulate
from stsbot.a20 import silent_map
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.keys import KeyGuard
from stsbot.a20.route import COST, EVENTS, NEOW
from stsbot.a20.silent_credit import RewardView, recommend
from stsbot.a20.silent_potions import POTIONS
from stsbot.a20.tactics import CARDS, RELICS, SOURCE, VERB
from stsbot.cli import positive, seed_value

KINDS = {
    "relic": "BOSS_RELIC",
    "rare": "CARD_REWARD",
    "reward": "CARD_REWARD",
    "event": "EVENT",
    "first_event": "EVENT",
    "neow": "NEOW",
    "shop": "SHOP",
    "camp": "CAMPFIRE",
    "upgrade": "DECK_SELECT",
    "map": "MAP",
}
EVENT_SET = (
    "MindBloom",
    "Winding Halls",
    "Drug Dealer",
    "Masked Bandits",
    "Back to Basics",
    "The Library",
)


def continuation_profile(profile):
    return "wave" if profile == "a0" else profile


class Continuation(Simulator):
    """Pack legal moves for training only. Evaluate policies separately on unmodified runs."""

    def __init__(self, args, *, packed=True):
        super().__init__(args)
        self.rule = Choices(self.game.schema, continuation_profile(args.profile))
        self.student = BattleStudent(self) if packed else None

    def infer(self, obs):
        if self.student is None:
            return super().infer(obs)
        mask = obs["mask"]
        moves = mask.argmax(1)
        rows = np.flatnonzero(mask.sum(1) > 1)
        if len(rows):
            moves[rows] = self.student({k: v[rows] for k, v in obs.items()})
        return moves

    def moves(self, active):
        moves = super().moves(active)
        obs = self.game.observe()
        rule = self.rule
        rule.reserve.retry(obs, active, moves, self.infer)
        self.guard.correct(obs, active, moves, self.infer)
        enabled = rule.eligible(obs)
        for i in np.flatnonzero(active & enabled):
            moves[i] = rule.choose({k: v[i] for k, v in obs.items()}, moves[i])
        return moves


class RestView(RewardView):
    """Separate the choice to smith from the subsequent choice of an upgrade."""

    def __init__(self, schema):
        super().__init__(schema)
        self.guard = KeyGuard(schema)
        self.camp = ("", *vocab_names()["campfire_option"])
        self.option = schema.code("option_kind", "CAMPFIRE")
        self.select = schema.code("decision_kind", "DECK_SELECT")
        self.upgrade = schema.code("select_purpose", "UPGRADE")

    def describe(self, obs, i):
        state = obs["scalars"][i]
        kind = state[self.s["decision_kind"]]
        if state[self.s["obs_overflow"]]:
            return None
        moves, names = [], []
        if kind == self.select and state[self.s["select_purpose"]] == self.upgrade:
            for m in np.flatnonzero(obs["mask"][i]):
                if VERB[m] == "SELECT_CARD":
                    moves.append(int(m))
                    names.append(CARDS[obs["cards"][i, SOURCE[m], 0]])
        elif kind == self.guard.choices["CAMPFIRE"]:
            view = {k: v[i] for k, v in obs.items()}
            for m in np.flatnonzero(view["mask"]):
                if VERB[m] != "CHOOSE_OPTION" or self.guard.restrict(view, m):
                    continue
                code, tag = view["options"][SOURCE[m], :2]
                if code == self.option:
                    moves.append(int(m))
                    names.append(self.camp[tag])
        if len(moves) < 2:
            return None
        row = self.deck.describe(obs, i)
        for k in ("floor", "act", "hp", "max_hp", "energy_master", "deck_size", "ruby_key"):
            row[k] = int(state[self.s[k]])
        row.update(choices=moves, names=names)
        return row


class ShopView(RewardView):
    """Compare purchases with leaving the same shop at the current price."""

    def __init__(self, schema):
        super().__init__(schema)
        self.price = schema.col("cards", "price")
        self.potion_id = schema.col("potions", "potion_id")
        self.kinds = schema.enums["option_kind"]

    def describe(self, obs, i):
        state = obs["scalars"][i]
        choices, names, prices, up = [], [], [], []
        for move in np.flatnonzero(obs["mask"][i]):
            verb = VERB[move]
            upgraded = 0
            if verb == "SELECT_CARD":
                card = obs["cards"][i, SOURCE[move]]
                name = "card/" + CARDS[card[0]]
                price = int(card[self.price])
                upgraded = int(card[self.deck.up] > 0)
            elif verb == "CHOOSE_OPTION":
                code, item, cost = obs["options"][i, SOURCE[move], :3]
                kind = self.kinds[code]
                if kind == "SHOP_RELIC":
                    name = "relic/" + RELICS[item]
                elif kind == "SHOP_POTION":
                    name = "potion/" + POTIONS[item]
                elif kind == "SHOP_PURGE":
                    name = "purge"
                else:
                    continue
                price = int(cost)
            elif verb == "SKIP":
                name, price = "", 0
            else:
                # Entering the shop and using/discarding a potion are
                # separate decisions, not alternatives to a purchase.
                continue
            choices.append(int(move))
            names.append(name)
            prices.append(price)
            up.append(upgraded)
        if "" not in names or len(choices) < 2:
            return None
        row = self.deck.describe(obs, i)
        for k in (
            "floor",
            "act",
            "hp",
            "max_hp",
            "energy_master",
            "deck_size",
            "gold",
            "potion_slots",
        ):
            row[k] = int(state[self.s[k]])
        row.update(
            choices=choices,
            names=names,
            prices=prices,
            up=up,
            potions=[POTIONS[p] for p in obs["potions"][i, :, self.potion_id] if p],
        )
        return row


def describe(kind, view, obs):
    if KINDS[kind] in ("CARD_REWARD", "SHOP", "CAMPFIRE", "DECK_SELECT", "MAP"):
        return view.describe(obs, 0)
    state = obs["scalars"][0]
    row = view.deck.describe(obs, 0)
    for k in ("floor", "act", "hp", "max_hp", "energy_master", "deck_size"):
        row[k] = int(state[view.s[k]])
    moves = [int(m) for m in np.flatnonzero(obs["mask"][0]) if VERB[m] == "CHOOSE_OPTION"]
    if KINDS[kind] == "EVENT":
        event = EVENTS[state[view.s["event_id"]]]
        names = [f"{event}/{SOURCE[m]}" for m in moves]
    elif kind == "neow":
        options = obs["options"][0]
        # Keep the cost in the label. The same rare blessing can have
        # different drawbacks in different games.
        names = [f"{NEOW[options[SOURCE[m], 1]]}/{COST[options[SOURCE[m], 2]]}" for m in moves]
        if any(n.startswith("/") for n in names):
            return None
    else:
        names = [RELICS[obs["options"][0, SOURCE[m], 1]] for m in moves]
    row.update(choices=moves, names=names)
    return row


def first_event_choices(floors, valid, mask):
    """Keep the first real choice per floor, omitting single-button introductions."""
    eligible = np.flatnonzero(valid & (mask[:, VERB == "CHOOSE_OPTION"].sum(1) >= 2))
    keep = np.zeros(len(valid), dtype=bool)
    _, first = np.unique(floors[eligible], return_index=True)
    keep[eligible[first]] = True
    return keep


def offers(args, schema, parents, shard):
    """Only training runs. Select decisions without looking at the rest of the run."""
    cfg = config_for("silent", ascension=0)
    kind = schema.code("decision_kind", KINDS[args.kind])
    views = {"shop": ShopView, "camp": RestView, "upgrade": RestView, "map": silent_map.PathView}
    view = views.get(args.kind, RewardView)(schema)
    s = view.s
    for r in parents[shard :: args.shards]:
        i = r["index"]
        actions = r["actions"]
        n = len(actions)
        seed = int(r["game_seed"])
        obs = schema.alloc_rows(n, tables=("scalars", "mask"))
        result = replay_games(cfg, [seed], actions, [0, n], None, obs, num_threads=1)
        if result["status"][0] or not result["terminated"][0] or result["t"][0] != n:
            raise ValueError("Invalid parent")
        st = obs["scalars"]
        valid = (
            (st[:, s["decision_kind"]] == kind)
            & (st[:, s["obs_overflow"]] == 0)
            & (obs["mask"].sum(1) >= 2)
        )
        floor = st[:, s["floor"]]
        if args.kind == "rare":
            valid &= np.isin(floor, [16, 33])
        if args.kind == "reward":
            valid &= ~np.isin(floor, [16, 33, 50])
        if args.kind == "event":
            valid &= np.isin(st[:, s["event_id"]], [EVENTS.index(e) for e in EVENT_SET])
        if args.kind == "first_event":
            valid = first_event_choices(floor, valid, obs["mask"])
        if not valid.any():
            continue
        parent = EnvEpisode(cfg, seed)
        step = 0
        for t in np.flatnonzero(valid).tolist():
            for action in actions[step:t]:
                if parent.step(action):
                    raise ValueError("Run ended before the offer")
            step = t
            row = describe(args.kind, view, parent.observation())
            if not row or actions[t] not in row["choices"] or len(row["choices"]) < 2:
                continue
            row.update(parent=i, step=t, prior=actions[t], worlds=[])
            seeds = [train_seed(args.seed, i, 100000 + t * 8 + j) for j in range(args.repeats)]
            yield parent, row, seeds


def branches(offers):
    for parent, row, seeds in offers:
        yield from siblings(parent, row, seeds)


def read_matched(stream, path):
    with gzip.open(path, "rt", encoding="utf8") as data:
        for row, (_, expected, seeds) in zip(map(json.loads, data), stream, strict=True):
            if dict(row, worlds=[]) != expected:
                raise ValueError("Offer differs from the original observation")
            if [w["seed"] for w in row["worlds"]] != list(map(str, seeds)):
                raise ValueError("Mismatched continuation seeds")
            for world in row["worlds"]:
                if len(world["results"]) != len(row["choices"]):
                    raise ValueError("Incomplete set of alternatives")
                for floor, act, outcome, killed in world["results"]:
                    if (
                        any(type(x) is not int for x in (floor, act, killed))
                        or not row["floor"] <= floor <= 56
                        or not row["act"] <= act <= 4
                        or outcome
                        not in ("VICTORY", "DEATH", "TURN_CAP", "DECISION_CAP", "STALLED")
                        or (outcome == "VICTORY" and act < 3)
                        or (floor >= 55 and act != 4)
                        or killed != int(outcome == "VICTORY" and act == 4)
                        or (killed and floor < 55)
                    ):
                        raise ValueError("Invalid continuation")
            yield row


def outcomes(world):
    return [
        (int(act == 4 or (act == 3 and outcome == "VICTORY")), int(floor >= 55), int(killed))
        for floor, act, outcome, killed in world["results"]
    ]


def stage(row, kind):
    if kind == "neow":
        return "start"
    return str(row["floor"] if kind in ("rare", "relic") else row["act"])


def fit(rows, kind, shrink=70):
    """Subtract the average of the other legal choices within each sampled world."""
    count, sums = Counter(), Counter()
    for row in rows:
        for world in row["worlds"]:
            utility = [clear + 0.2 * heart + 0.5 * kill for clear, heart, kill in outcomes(world)]
            total = sum(utility)
            for name, score in zip(row["names"], utility, strict=True):
                target = score - (total - score) / (len(utility) - 1)
                for f in ("0", stage(row, kind)):
                    count[f, name] += 1
                    sums[f, name] += target
    values = {}
    for (f, name), n in sorted(count.items()):
        mean = sums["0", name] / (count["0", name] + shrink)
        value = mean if f == "0" else (sums[f, name] + shrink * mean) / (n + shrink)
        values.setdefault(f, {})[name] = round(value, 6)
    return values


def differences(counts, before, after):
    for j, key in enumerate(("clear", "heart", "kill")):
        counts[key + "_gain"] += int(after[j] > before[j])
        counts[key + "_loss"] += int(after[j] < before[j])


def attribution(rows, kind, *, against_skip=False):
    """Measure both directions of a win flip against one choice in the same offer."""
    data = {}
    for row in rows:
        group = data.setdefault(stage(row, kind), {})
        prior = row["choices"].index(row["prior"])
        reference = row["names"].index("") if against_skip else prior
        for world in row["worlds"]:
            y = outcomes(world)
            for i, name in enumerate(row["names"]):
                if against_skip and i == reference:
                    continue
                counts = group.setdefault(name or "skip", Counter())
                counts["samples"] += 1
                counts["chosen_by_parent"] += int(i == prior)
                counts["clears"] += y[i][0]
                counts["kills"] += y[i][2]
                differences(counts, y[reference], y[i])
    return data


def compare(rows, kind, margin=0.04):
    """One move at a time. All decisions of one run stay in the same fold."""
    totals = Counter()
    for fold in range(5):
        model = fit((r for r in rows if r["parent"] % 5 != fold), kind)
        for r in rows:
            if r["parent"] % 5 != fold:
                continue
            table = model.get(stage(r, kind), {})
            prior = r["choices"].index(r["prior"])
            values = [table.get(k, 0) for k in r["names"]]
            best = max(range(len(values)), key=values.__getitem__)
            if values[best] <= values[prior] + margin:
                continue
            for world in r["worlds"]:
                y = outcomes(world)
                totals["changes"] += 1
                differences(totals, y[prior], y[best])
    return dict(totals)


def context_weights(groups, ridge, **kwargs):
    """Use the same milestones as fit(), conditioned on the public state."""
    from scripts.silent_credit_fit import fit_folds

    def average(row):
        return np.mean([outcomes(world) for world in row["worlds"]], axis=0)

    return fit_folds(groups, ridge, target=average, importance=np.array([1.0, 0.2, 0.5]), **kwargs)


def reward_models(groups, ridge=48, margin=4):
    folds, weights = context_weights(groups, ridge)
    # recommend() returns scores in hundredths of a unit.
    spec = {"first_floor": 1, "margin": margin, "ridge": ridge}
    return [dict(spec, weights=w) for w in folds], dict(spec, weights=weights)


def reward_policy(rows, ridge=48, margin=4):
    return reward_models([rows], ridge, margin)[1]


def map_models(groups, columns, ridge=32, margin=0.04):
    folds, weights = context_weights(
        groups, ridge, encode=lambda row: silent_map.design(row, columns), decimals=8
    )
    spec = {"columns": columns, "margin": margin, "ridge": ridge}
    return [dict(spec, weights=w) for w in folds], dict(spec, weights=weights)


def map_policy(rows, columns, ridge=32, margin=0.04):
    return map_models([rows], columns, ridge, margin)[1]


def learn_rewards(rows, *, path_columns=None):
    """Hold out all offers of a parent together and score one change at a time."""
    groups = [[r for r in rows if r["parent"] % 5 == i] for i in range(5)]
    if path_columns is not None:
        models, final = map_models(groups, path_columns)
    else:
        models, final = reward_models(groups)
    return measure_policies(groups, models, final, paths=path_columns is not None)


def measure_policies(groups, models, final, *, paths=False):
    """Compare only within a held-out offer and its common continuation world."""
    totals = Counter()
    by_act = {}
    changes = {}
    for group_rows, policy in zip(groups, models, strict=True):
        for r in group_rows:
            if paths:
                move = silent_map.recommend(r, r["prior"], policy)
            else:
                move, _ = recommend(r, r["prior"], policy)
            if move == r["prior"]:
                continue
            prior = r["choices"].index(r["prior"])
            chosen = r["choices"].index(move)
            group = by_act.setdefault(str(r["act"]), Counter())
            old = r["names"][prior] or "skip"
            new = r["names"][chosen] or "skip"
            pair = changes.setdefault(old, {}).setdefault(new, Counter())
            for world in r["worlds"]:
                y = outcomes(world)
                for counts in (totals, group, pair):
                    counts["changes"] += 1
                    differences(counts, y[prior], y[chosen])
    return {
        "cross_validation": totals,
        "by_act": by_act,
        "by_change": changes,
        "policy": final,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--seed", type=seed_value, default=681284)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--profile", choices=A0_PRESETS, default="a0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--games", type=positive, default=1024)
    p.add_argument("--repeats", type=int, choices=range(1, 9), default=1)
    p.add_argument("--shards", type=positive, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--batch", type=positive, default=384)
    p.add_argument(
        "--fit", action="store_true", help="Check all shards against their parents and fit scores"
    )
    p.add_argument(
        "--learn", action="store_true", help="Also fit a contextual model for rewards or paths"
    )
    args = p.parse_args()
    if args.learn and (not args.fit or args.kind not in ("reward", "map")):
        p.error("--learn requires reward or map with --fit")
    if not 0 <= args.shard < args.shards or args.shards > args.games:
        p.error("Invalid shard number or shard count")
    args.device = "cpu"
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    parents = training_runs(args.source, args.seed, args.games, args.profile)
    prefix = f"fork-{args.kind}-{args.seed}"

    def path(shard):
        return args.output / f"{prefix}-{shard}.jsonl.gz"

    if not args.fit:
        sim = Continuation(args)
        stream = offers(args, sim.game.schema, parents, args.shard)
        simulate(sim, branches(stream), path(args.shard))
        return
    schema = Runs(1, 0, character="silent", ascension=0).schema
    rows = []
    for j in range(args.shards):
        rows.extend(read_matched(offers(args, schema, parents, j), path(j)))
    if not rows:
        raise ValueError("No offers to fit")
    data = {
        "kind": args.kind,
        "seed": args.seed,
        "profile": args.profile,
        "episodes": args.games,
        "offers": len(rows),
        "repeats": args.repeats,
        "branches": sum(len(r["choices"]) for r in rows) * args.repeats,
        "cross_validation": compare(rows, args.kind),
        "by_action": attribution(rows, args.kind),
        "values": fit(rows, args.kind),
    }
    if args.kind in ("reward", "shop"):
        data["vs_skip"] = attribution(rows, args.kind, against_skip=True)
    if args.kind in (
        "reward",
        "neow",
        "shop",
        "camp",
        "upgrade",
        "map",
        "first_event",
    ) or args.profile not in (
        "a0",
        "wave",
    ):
        data["continuation"] = continuation_profile(args.profile)
    (args.output / f"{prefix}.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    print(len(rows), data["cross_validation"])
    if args.learn:
        if len({r["parent"] % 5 for r in rows}) != 5:
            p.error("Expected training parents in all five folds")
        columns = silent_map.PathView(schema).columns if args.kind == "map" else None
        learned = learn_rewards(rows, path_columns=columns)
        dest = args.output / f"{args.kind}-model-{args.seed}.json"
        dest.write_text(json.dumps(learned, indent=2, sort_keys=True) + "\n", encoding="utf8")
        print("Context", learned["cross_validation"], flush=True)


if __name__ == "__main__":
    main()
