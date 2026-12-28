"""Paired Silent A0 training examples at boss entrances and combat turns.

The map fork is a synthetic card experiment. The combat fork assigns
offline credit from training runs. The clock comparison instead repeats
each real Time Eater fight with and without the public timing policy.
"""

import argparse
import gzip
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sts_env import replay_episodes, replay_games, train_seed

from scripts.silent_ascent import A0_PRESETS
from scripts.silent_credit_train import Simulator
from scripts.silent_summit import read
from stsbot.a20.environment import config_for
from stsbot.a20.refinement import RichEncoder
from stsbot.a20.silent_finisher import TimeWarp
from stsbot.a20.silent_plans import BOSSES, label
from stsbot.a20.silent_targets import SilentBossTargets
from stsbot.a20.silent_tempo import TimeEaterSearch
from stsbot.a20.tactics import LAYOUT, SOURCE, VERB
from stsbot.cli import positive, seed_value

CARDS = (
    "Noxious Fumes",
    "After Image",
    "Footwork",
    "Caltrops",
    "Leg Sweep",
    "Malaise",
    "Blade Dance",
    "Wraith Form v2",
)


class BattleStudent:
    """Run the frozen student on legal choices only, without padding.

    A single fight uses one head. Full continuations also apply the guide
    and route different floors in the same batch to the appropriate head.
    """

    def __init__(self, sim, floor=None):
        self.actor = sim.actor
        self.device = sim.device
        if floor is None:
            self.encode = sim.encode
            self.head = None
            return
        if floor == 33:
            self.head = self.actor.city
        elif floor >= self.actor.endgame_floor:
            self.head = self.actor.endgame
        else:
            self.head = self.actor.refine
        self.encode = RichEncoder(sim.game.schema, "silent", self.actor.tactical)

    @staticmethod
    def _pool(v, ix, count):
        return v.new_zeros((len(count), v.shape[1])).index_add_(0, ix, v) / count

    def _delta(self, head, moves, ids, choices, states, context, ix, count):
        options = head.options(torch.cat((moves, head.emb(ids).flatten(1), choices / 10), 1))
        common = head.common(states)
        state = head.actor(torch.cat((common, context / 10, self._pool(options, ix, count)), 1))
        return head.delta(torch.cat((options, options * state.index_select(0, ix)), 1)).flatten()

    @torch.inference_mode()
    def scores(self, obs):
        x = self.encode(obs)
        actor, head = self.actor, self.head
        row, col = torch.where(x.actions >= 0)
        ids = x.ids[row, col].to(self.device)
        moves = x.moves[row, col].to(self.device)
        states = x.state.to(self.device)
        ix = row.to(self.device)
        count = (x.actions >= 0).sum(1, keepdim=True).to(self.device)

        choices = actor.move(torch.cat((moves, actor.embedding(ids).flatten(1)), 1))
        pooled = self._pool(choices, ix, count)
        context = actor.context(torch.cat((states[:, : actor.dims[0]], pooled), 1))
        logits = actor.policy(choices + context.index_select(0, ix)).flatten()
        best = logits.new_full((len(count),), -torch.inf)
        best.scatter_reduce_(0, ix, logits, reduce="amax")
        prior = (0.70 * (logits - best.index_select(0, ix))).clamp_min(-8)
        drafts = []
        if head is not None:
            prior += self._delta(head, moves, ids, choices, states, context, ix, count)
        else:
            # Route rows exactly as Student.forward does, but only run each
            # refinement on the moves belonging to its own observations.
            floor = (states[:, 1] * 57).round()
            city = (floor == 33) & (states[:, 6] > 0)
            late = floor >= actor.endgame_floor
            for h, use in (
                (actor.refine, ~(city | late)),
                (actor.city, city),
                (actor.endgame, late),
            ):
                keep = torch.where(use)[0]
                if not len(keep):
                    continue
                pick = torch.where(use.index_select(0, ix))[0]
                owners = use.cumsum(0).index_select(0, ix[pick]) - 1
                prior[pick] += self._delta(
                    h,
                    moves[pick],
                    ids[pick],
                    choices[pick],
                    states[keep],
                    context[keep],
                    owners,
                    count[keep],
                )
                if h.draft is not None:
                    drafts.append((h.draft, use.cpu()))
        scores = torch.full(x.actions.shape, -torch.inf)
        scores[row, col] = prior.cpu()
        for draft, use in drafts:
            scores = torch.where(use[:, None], draft(x, scores), scores)
        return x.actions.numpy(), scores.numpy()

    def __call__(self, obs):
        actions, scores = self.scores(obs)
        return actions[np.arange(len(actions)), scores.argmax(1)]


def training_runs(source, seed, games, profile="rest_draft_craft"):
    rows = read(source / f"{profile}-{seed}-{games}.jsonl.gz")
    if len(rows) != games or any(
        int(r["game_seed"]) != train_seed(seed, i, 0) for i, r in enumerate(rows)
    ):
        raise ValueError("Expected the requested training seeds in order")
    return rows


def entrances(schema, rows, floor):
    """Restore the final map decision before the battle, before drawing a hand."""
    cfg = config_for("silent", ascension=0)
    levels = schema.col("scalars", "floor")
    boss = schema.col("scalars", "act_boss_id")
    kind = schema.col("scalars", "decision_kind")
    entrants = [r for r in rows if r["floor"] >= floor]
    for first in range(0, len(entrants), 16):
        group = entrants[first : first + 16]
        offsets = np.cumsum([0] + [len(r["actions"]) for r in group])
        args = (
            cfg,
            [int(r["game_seed"]) for r in group],
            [a for r in group for a in r["actions"]],
            offsets,
        )
        obs = schema.alloc_rows(int(offsets[-1]), tables=("scalars", "mask"))
        result = replay_games(*args, None, obs, num_threads=2)
        if (
            result["status"].any()
            or not result["terminated"].all()
            or not np.array_equal(result["t"], np.diff(offsets))
        ):
            raise ValueError("Incomplete training replay")
        points = []
        names = []
        for lo, hi in itertools.pairwise(offsets):
            st = obs["scalars"][lo:hi]
            at = np.flatnonzero(st[:, levels] == floor)
            if (
                not len(at)
                or not at[0]
                or st[at[0] - 1, kind] != schema.code("decision_kind", "MAP")
            ):
                raise ValueError("Missing map decision before the battle")
            points.append(int(at[0] - 1))
            names.append(BOSSES[st[at[0], boss]] if floor <= 50 else str(floor))
        episodes, _ = replay_episodes(*args, points, num_threads=2)
        for ep, row, step, name in zip(episodes, group, points, names, strict=True):
            if ep is None:
                raise ValueError("Cannot restore map")
            yield ep, row, step, name


def additions(parent, action, record, world):
    """Every edit gets the same pre-combat RNG. The parent is never stepped."""
    record.update(world=world, results={})
    for name in ("", *CARDS):
        sample = parent.copy()
        if name:
            sample.add_card(name, 0)
        sample.determinize(world)
        slot = record["results"][name or "skip"] = []
        yield sample, action, slot


def candidates(obs, prior, energy, played):
    """One action per distinct card, upgrade, cost and target at the first decision."""

    def key(move):
        target = int(LAYOUT["tgt_row"][move])
        card = obs["cards"][0, SOURCE[move]] if VERB[move] == "PLAY" else None
        return label(obs, move), target, (int(card[4]), int(card[6])) if card is not None else ()

    seen = {key(prior)}
    choices = []
    for move in np.flatnonzero(obs["mask"][0]):
        if VERB[move] not in ("PLAY", "USE_POTION", "END_TURN"):
            continue
        # Do not spend a branch idling a full hand with two or more energy.
        if VERB[move] == "END_TURN" and energy > 1 and not played:
            continue
        signature = key(move)
        if signature not in seen:
            choices.append(int(move))
            seen.add(signature)
    return choices


def substitutions(schema, parent, row, step, info, records, *, matched=False):
    """Substitute just one action, then restore the original policy for all later turns.

    In matched mode also replay the chosen move with the same continuation
    policy as the alternatives. The actual hidden state is shared only for
    offline labels, never as an input to an action score.
    """
    s = {c.name: c.offset for c in schema["scalars"].columns}
    combat = schema.code("decision_kind", "COMBAT_TURN")
    if parent.step(row["actions"][step]):
        raise ValueError("Unexpected terminal map")
    seen = set()
    for t in range(step + 1, len(row["actions"])):
        obs = parent.observation()
        state = obs["scalars"][0]
        turn = int(state[s["turn"]])
        if state[s["floor"]] != info["floor"] or turn <= 0:
            break
        prior = row["actions"][t]
        if (
            state[s["decision_kind"]] == combat
            and turn not in seen
            and not state[s["obs_overflow"]]
            and obs["mask"][0].sum() > 1
        ):
            seen.add(turn)
            moves = candidates(obs, prior, state[s["energy"]], state[s["cards_played_this_turn"]])
            if moves:
                record = dict(
                    info,
                    step=t,
                    turn=turn,
                    prior=prior,
                    old=label(obs, prior),
                    moves=moves,
                    names=[label(obs, a) for a in moves],
                    outcomes=[[] for _ in moves],
                )
                records.append(record)
                if matched:
                    record["control"] = []
                    yield parent, prior, record["control"]
                for move, slot in zip(moves, record["outcomes"], strict=True):
                    yield parent, move, slot
        if parent.step(prior):
            break


def jobs(args, schema, records):
    for seed in args.seeds:
        rows = training_runs(args.source, seed, args.games, args.profile)
        for parent, row, t, name in entrances(schema, rows, args.floor):
            won = row["floor"] > args.floor or row["outcome"] == "VICTORY"
            info = {
                "seed": seed,
                "i": row["index"],
                "floor": args.floor,
                "name": name,
                "won": int(won),
            }
            if args.task == "cards":
                info.update(t=t, deck=sorted(c["id"] for c in parent.deck()))
                records.append(info)
                yield from additions(parent, row["actions"][t], info, 1031 + args.floor * 7919)
            elif args.task == "targets":
                if name not in ("Collector", "Automaton"):
                    continue
                info.update(t=t, control=[], first=[], targets=[], first_edit=[], edits=[])
                records.append(info)
                for arm in ("control", "first", "targets"):
                    log = info["first_edit" if arm == "first" else "edits"]
                    yield parent, row["actions"][t], info[arm], (arm, log)
            elif args.task in ("clock", "tempo"):
                if name != "Time Eater":
                    continue
                # Start before the opening draw. Recompute the control too so
                # the packed inference path is the same on both sides.
                arms = (
                    ("timing", "tempo")
                    if args.task == "tempo"
                    else ("control", "last_play", "timing")
                )
                info.update(t=t, edits=[], **{arm: [] for arm in arms})
                records.append(info)
                for arm in arms:
                    yield parent, row["actions"][t], info[arm], (arm, info["edits"])
            else:
                yield from substitutions(
                    schema, parent, row, t, info, records, matched=args.task == "matched"
                )


def matched_counts(records):
    """Count conditional flips per action and distinct opportunities per fight."""
    fights = defaultdict(list)
    cards = defaultdict(Counter)
    seen = set()
    for r in records:
        key = (r["seed"], r["i"], r["floor"])
        turn = (*key, r["turn"])
        moves = [r["prior"], *r["moves"]]
        if (
            turn in seen
            or len(moves) < 2
            or len(set(moves)) != len(moves)
            or len(r["names"]) != len(moves) - 1
            or r["won"] not in (0, 1)
            or any(v not in ([0], [1]) for v in (r["control"], *r["outcomes"]))
        ):
            raise ValueError("Duplicate or incomplete matched turn")
        seen.add(turn)
        fights[key].append(r)
        if len(r["names"]) != len(r["outcomes"]):
            raise ValueError("Incomplete matched outcomes")

    bosses = defaultdict(Counter)
    for rows in fights.values():
        boss, won = rows[0]["name"], rows[0]["won"]
        if any((r["name"], r["won"]) != (boss, won) for r in rows):
            raise ValueError("Inconsistent parent fight")
        counts = bosses[boss]
        counts["fights"] += 1
        counts["won"] += won
        counts["decisions"] += len(rows)
        counts["branches"] += sum(len(r["moves"]) + 1 for r in rows)
        counts["control_mismatches"] += sum(r["control"] != [won] for r in rows)
        # Never credit a change caused solely by switching the follow-up policy.
        counts["recoverable"] += not won and any(
            r["control"] == [0] and [1] in r["outcomes"] for r in rows
        )
        counts["at_risk"] += bool(won) and any(
            r["control"] == [1] and [0] in r["outcomes"] for r in rows
        )
        # A card may recur for many turns, or target several enemies. Record
        # both the number of flips and how many different fights they affect.
        by_move = defaultdict(list)
        for r in sorted(rows, key=lambda x: x["turn"]):
            options = zip(r["moves"], r["names"], r["outcomes"], strict=True)
            for _, name, result in sorted(options):
                by_move[name].append(result[0] - r["control"][0])
        for name, deltas in by_move.items():
            card = cards[boss, name]
            card["trials"] += len(deltas)
            card["gain"] += deltas.count(1)
            card["loss"] += deltas.count(-1)
            card["fights"] += 1
            card["gain_fights"] += 1 in deltas
            card["loss_fights"] += -1 in deltas
            card["first_gain"] += deltas[0] == 1
            card["first_loss"] += deltas[0] == -1
    return {
        "bosses": dict(bosses),
        "alternatives": [
            {"boss": boss, "move": move, **counts} for (boss, move), counts in sorted(cards.items())
        ],
    }


@torch.inference_mode()
def simulate(sim, floor, pending, *, clock=False, tempo=False, targets=False, matched=False):
    game = sim.game
    actor = BattleStudent(sim, floor)
    active = np.zeros(len(game.observe()["mask"]), bool)
    slots = [None] * len(active)
    override = SilentBossTargets(game.schema) if targets or matched else None
    if clock or tempo:
        override = TimeWarp(game.schema)
    forecast = TimeEaterSearch(game, actor) if tempo else None
    comparisons = [None] * len(active)
    victory = game.schema.col("events", "combat_won")
    steps = 0
    finished = 0
    while True:
        obs = game.observe()
        moves = obs["mask"].argmax(1)
        choose = active & (obs["mask"].sum(1) > 1)
        if choose.any():
            moves[choose] = actor({k: v[choose] for k, v in obs.items()})
        if override:
            for i in np.flatnonzero(choose):
                if matched:
                    # Both sides use the same floor 33 targeting and floor 50
                    # timing rules, even when the parent predates those rules.
                    current = {k: v[i] for k, v in obs.items()}
                    moves[i] = override.choose(current, int(moves[i]))
                    continue
                arm, edits = comparisons[i]
                before = int(moves[i])
                if arm == "control" or (arm == "last_play" and VERB[before] != "PLAY"):
                    continue
                current = {k: v[i] for k, v in obs.items()}
                if arm == "first" and edits:
                    continue
                moves[i] = override.choose(current, before)
                if targets:
                    if before != moves[i]:
                        view = {k: v[i : i + 1] for k, v in obs.items()}
                        turn = int(obs["scalars"][i, override.s["turn"]])
                        edits.append(
                            [
                                turn,
                                label(view, before),
                                int(LAYOUT["tgt_row"][before]),
                                int(LAYOUT["tgt_row"][moves[i]]),
                            ]
                        )
                    continue
                if arm == "tempo":
                    before = int(moves[i])
                    moves[i] = forecast.choose(current, before, slot=i)
                if arm == ("tempo" if tempo else "timing") and before != moves[i]:
                    view = {k: v[i : i + 1] for k, v in obs.items()}
                    turn = int(obs["scalars"][i, override.s["turn"]])
                    edits.append([turn, label(view, before), label(view, moves[i])])
        for i in np.flatnonzero(~active):
            job = next(pending, None)
            if job is None:
                break
            if override and not matched:
                parent, moves[i], slots[i], comparisons[i] = job
            else:
                parent, moves[i], slots[i] = job
            # load_episode copies the whole state before the generator advances.
            game.env.load_episode(i, parent)
            active[i] = True
        if not active.any():
            break
        out = game.step(moves)
        won = out["events"][:, victory] > 0
        for i in np.flatnonzero(active & (won | out["terminated"].astype(bool))):
            slots[i].append(int(won[i]))
            active[i] = False
            finished += 1
        steps += 1
        if steps % 500 == 0:
            print("completed battles", finished, flush=True)
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cards", "moves", "matched", "clock", "tempo", "targets"))
    parser.add_argument("--floor", type=int, choices=(16, 33, 50, 54, 55), required=True)
    parser.add_argument(
        "--profile", choices=("rest_draft_craft", *A0_PRESETS), default="rest_draft_craft"
    )
    parser.add_argument("--seeds", type=seed_value, nargs="+", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--games", type=positive, default=1024)
    parser.add_argument("--batch", type=positive, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, help="Per-boss and per-move counts for matched")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate training seed")
    if args.task in ("clock", "tempo") and args.floor != 50:
        parser.error("Time Eater is only available on floor 50")
    if args.task == "targets" and args.floor != 33:
        parser.error("Act II target comparisons require floor 33")
    if args.task == "matched" and args.floor not in (33, 50):
        parser.error("Matched boss choices require floor 33 or 50")
    if args.summary and (args.task != "matched" or args.summary.resolve() == args.output.resolve()):
        parser.error("--summary needs matched and a separate file")
    args.seed = args.seeds[0]
    torch.set_num_threads(1)
    sim = Simulator(args)
    records = []
    count = simulate(
        sim,
        args.floor,
        jobs(args, sim.game.schema, records),
        clock=args.task == "clock",
        tempo=args.task == "tempo",
        targets=args.task == "targets",
        matched=args.task == "matched",
    )
    if not records:
        raise ValueError("No matching decisions")
    if args.task == "matched":
        summary = matched_counts(records)
        print(summary["bosses"])
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf8"
            )
    if args.task == "targets":
        if any(r["first_edit"] != r["edits"][:1] for r in records):
            raise ValueError("The once and repeated rules disagree on the first change")
        for name in ("Automaton", "Collector"):
            fights = [r for r in records if r["name"] == name]
            print(
                name,
                len(fights),
                {arm: sum(r[arm][0] for r in fights) for arm in ("control", "first", "targets")},
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    args.output.write_bytes(gzip.compress(raw.encode(), mtime=0))
    print("decisions", len(records), "battles", count)
    if args.task == "tempo":
        print(
            "Time Eater wins with timing",
            sum(r["timing"][0] for r in records),
            "with tempo",
            sum(r["tempo"][0] for r in records),
            "gains",
            sum(r["tempo"][0] > r["timing"][0] for r in records),
            "losses",
            sum(r["tempo"][0] < r["timing"][0] for r in records),
        )
    if args.task == "clock":
        print(
            "Time Eater",
            len(records),
            "wins",
            sum(r["control"][0] for r in records),
            "->",
            sum(r["last_play"][0] for r in records),
            "->",
            sum(r["timing"][0] for r in records),
            "gains",
            sum(r["timing"][0] > r["control"][0] for r in records),
            "losses",
            sum(r["timing"][0] < r["control"][0] for r in records),
        )


if __name__ == "__main__":
    main()
