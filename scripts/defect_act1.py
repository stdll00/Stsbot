"""Play the Defect from Neow, or collect matched Act 1 card interventions."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seed, replay_episodes, train_seed

from stsbot.a20.defect_act1 import SplitSearch, offers
from stsbot.a20.defect_boss import BOSSES
from stsbot.a20.environment import CONFIG, Runs, config_for
from stsbot.a20.evaluate import SmallPolicy
from stsbot.a20.heart import terminal_result
from stsbot.a20.student import Student
from stsbot.cli import positive, seed_value

MODEL = Path("models/a20/defect/keyed.npz")


def finish(games, policy, rows, forced=None, target=1):
    """Stop at actual act transition or terminal result, never at boss entry."""
    active = np.ones(len(rows), dtype=bool)
    s = policy.encode.scalars
    combat = games.schema.code("decision_kind", "COMBAT_TURN")
    boss = games.schema.code("room_symbol", "BOSS")
    boss_won = games.schema.col("events", "boss_won")
    for step in range(CONFIG["decision_cap"]):
        state = games.observe()["scalars"]
        actions = forced if step == 0 and forced is not None else policy.actions(active)[0]
        result = games.step(actions)
        for i in np.flatnonzero(active):
            row = rows[i]
            row["actions"].append(int(actions[i]))
            if state[i, s.act] == 1 and state[i, s.room_kind] == boss:
                if state[i, s.decision_kind] == combat:
                    row.setdefault("act1_boss", BOSSES[state[i, s.act_boss_id]])
                    row.setdefault("act1_boss_hp", int(state[i, s.hp]))
                if result["events"][i, boss_won]:
                    row["act1_boss_won"] = True
            if result["terminated"][i]:
                if target == 4:
                    row.update(terminal_result(games, i, state[i], result))
                    row["clear"] = bool(row["heart_killed"])
                else:
                    stats = games.result(i)
                    row.update(
                        floor=stats["floor"],
                        outcome=stats["outcome"],
                        clear=stats["outcome"] == "VICTORY" and stats["act"] >= target,
                    )
            elif result["scalars"][i, s.act] > target:
                row.update(floor=int(state[i, s.floor]), outcome="ADVANCE", clear=True)
            else:
                continue
            active[i] = False
        if not active.any():
            return rows
    raise RuntimeError("Did not finish all games")


def collect(games, policy, rows, level):
    """One optional offer per start. Choose the floor before observing the outcome."""
    active = np.ones(len(rows), dtype=bool)
    s = policy.encode.scalars
    reward = games.schema.code("decision_kind", "CARD_REWARD")
    groups = []
    while active.any():
        obs = games.observe()
        actions, _ = policy.actions(active)
        for i in np.flatnonzero(active):
            row = rows[i]
            state = obs["scalars"][i]
            floor = int(state[s.floor])
            if floor >= 16:
                active[i] = False
                continue
            if state[s.decision_kind] == reward and floor >= 1 + row["index"] % 10:
                options = offers(obs, i)
                if "SKIP" in options.values() and len(options) >= 2 and actions[i] in options:
                    active[i] = False
                    row.update(
                        floor=floor,
                        boss=BOSSES[state[s.act_boss_id]],
                        hp=int(state[s.hp]),
                        deck_size=int(state[s.deck_size]),
                        prior=int(actions[i]),
                        branches=[
                            {"action": a, "card": name, "actions": []}
                            for a, name in options.items()
                        ],
                    )
                    groups.append(row)
                    continue
            row["actions"].append(int(actions[i]))
        result = games.step(actions)
        for i in np.flatnonzero(active & (result["terminated"] > 0)):
            games.result(i)
            active[i] = False
    if not groups:
        return []
    # Clone the exact pre-choice state offline. No re-rolling or search on live RNG.
    offsets = np.cumsum([0] + [len(g["actions"]) for g in groups])
    episodes, _ = replay_episodes(
        config_for("defect", ascension=level),
        [g["game_seed"] for g in groups],
        [a for g in groups for a in g["actions"]],
        offsets,
        None,
        num_threads=1,
    )
    branches = [b for g in groups for b in g["branches"]]
    forks = Runs(len(branches), 0, character="defect", ascension=level)
    slot = 0
    for episode, group in zip(episodes, groups, strict=True):
        if episode is None:
            raise ValueError("Invalid prefix")
        for branch in group["branches"]:
            forks.env.load_episode(slot, episode)
            for k, v in episode.observation().items():
                forks.observe()[k][slot] = v
            if offers(forks.observe(), slot).get(branch["action"]) != branch["card"]:
                raise ValueError("Mismatched offer")
            slot += 1
    finish(
        forks,
        SmallPolicy(forks, policy.model, "keys"),
        branches,
        np.array([b["action"] for b in branches], np.int32),
    )
    return sorted(groups, key=lambda g: g["index"])


def batch(task):
    args, indices = task
    torch.set_num_threads(1)
    model = Student.load(MODEL, "defect")
    rows = [
        {
            "seed": args.seed,
            "index": i,
            "game_seed": int(
                train_seed(args.seed, 0, i) if args.mode == "collect" else eval_seed(args.seed, i)
            ),
            "ascension": args.level,
            "actions": [],
        }
        for i in indices
    ]
    games = Runs(
        len(rows), args.seed, [r["game_seed"] for r in rows], "defect", ascension=args.level
    )
    policy = SmallPolicy(games, model, "keys")
    if args.mode == "collect":
        return collect(games, policy, rows, args.level)
    if args.mode == "play":
        policy = SmallPolicy(games, model, "defect-act1")
        policy.defect.expedition = not args.boss_only
        if args.merged or args.split or args.learned_relics:
            policy.defect.use_merged_policy()
        if args.deck_only or args.rare_only:
            policy.defect.use_deck_policy()
        if args.beyond_only or args.routes_only or args.no_support:
            policy.defect.use_beyond_policy()
        if args.routes_only or args.no_support:
            policy.defect.builder.beyond_support = False
        # These archived comparisons all used the same experimental Act 4 policy.
        if (
            args.endgame
            or args.heart_relics
            or args.fight_cost
            or args.heart_draft
            or args.heart_bloom
            or args.heart_elites
        ):
            policy.defect.use_endgame_policy()
        if args.heart_relics:
            policy.defect.builder.heart_relics = True
        if args.fight_cost:
            policy.defect.fight_search = True
        if args.heart_draft:
            policy.defect.builder.heart_draft = True
        if args.heart_bloom or args.heart_elites:
            policy.defect.key_route.keep_healing = True
        if args.heart_elites:
            policy.defect.elite_search = True
        if args.pre_heart:
            policy.defect.use_pre_heart_policy()
        if args.spire_only:
            policy.defect.use_spire_policy()
        if args.pre_summit or args.city_only or args.shop_only:
            policy.defect.use_city_policy()
        if args.city_only:
            policy.defect.builder.shop_ascension = None
        if args.shop_only:
            policy.defect.builder.shop_ascension = args.level
        if (args.shop_only or args.no_credit) and policy.defect.builder:
            policy.defect.builder.city_draft = False
        if args.routes_only:
            policy.defect.rollout = None
        if args.rare_only:
            policy.defect.builder = None
        if args.previous:
            policy.defect.previous = True
        if args.split:
            policy.defect.split = SplitSearch(games)
        if args.learned_relics:
            policy.defect.relic_gain = json.loads(
                Path("models/a20/defect/act1-relics.json").read_text(encoding="utf8")
            )
        if args.no_credit:
            policy.defect.credit = {}
            policy.defect.rare_gain = {}
        if args.no_boss_search:
            policy.defect.search_boss = False
    if args.target == 4:
        fingerprint = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        for row in rows:
            row.update(
                character="defect",
                strategy="defect-act1" if args.mode == "play" else "keys",
                model_sha256=fingerprint,
            )
    return finish(games, policy, rows, target=args.target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "baseline", "play"])
    parser.add_argument("--level", type=int, choices=range(21), default=0)
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--episodes", type=positive, default=256)
    parser.add_argument("--batch", type=positive, default=64)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument(
        "--target",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="stop after this act (4 plays to the end and counts Heart kills only)",
    )
    parser.add_argument("--output", type=Path, required=True)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument(
        "--boss-only", action="store_true", help="use the first boss-aware policy"
    )
    versions.add_argument(
        "--rare-only", action="store_true", help="only change the Act 1 boss reward from PR 3"
    )
    versions.add_argument(
        "--deck-only", action="store_true", help="use the initial PR 5 deck policy"
    )
    versions.add_argument(
        "--routes-only",
        action="store_true",
        help="add only key routes and campfires to --deck-only",
    )
    versions.add_argument(
        "--no-support", action="store_true", help="omit the additional Act 3 support cards at A0"
    )
    versions.add_argument(
        "--endgame", action="store_true", help="try A20 Shield and Spear and Heart search"
    )
    versions.add_argument(
        "--heart-relics",
        action="store_true",
        help="use --endgame plus deck-aware A20 boss relic picks",
    )
    versions.add_argument(
        "--fight-cost", action="store_true", help="use --endgame plus Act 2 and 3 non-boss search"
    )
    versions.add_argument(
        "--heart-draft", action="store_true", help="use --endgame plus A20 City reward scores"
    )
    versions.add_argument(
        "--heart-bloom", action="store_true", help="use --endgame plus the Mind Bloom fight"
    )
    versions.add_argument(
        "--heart-elites", action="store_true", help="add A20 Act 3 elite rescue to --heart-bloom"
    )
    versions.add_argument(
        "--spire-only", action="store_true", help="add only Shield and Spear search to PR 5"
    )
    versions.add_argument("--pre-heart", action="store_true", help="freeze the policy at PR 5")
    versions.add_argument("--pre-summit", action="store_true", help="freeze the policy at c36e8d9")
    versions.add_argument("--beyond-only", action="store_true", help="freeze the policy at 5b14f0c")
    versions.add_argument(
        "--city-only", action="store_true", help="add only the learned City boss reward"
    )
    versions.add_argument(
        "--shop-only",
        action="store_true",
        help="try the Act 3 shop priorities alone at the selected level",
    )
    versions.add_argument("--merged", action="store_true", help="use the merged PR 3 policy")
    versions.add_argument("--previous", action="store_true", help="use the initial Act 1 policy")
    versions.add_argument(
        "--learned-relics", action="store_true", help="try paired A20 boss relic scores"
    )
    parser.add_argument("--split", action="store_true", help="try forcing a split before Slam")
    parser.add_argument("--no-credit", action="store_true")
    parser.add_argument("--no-boss-search", action="store_true")
    args = parser.parse_args()
    other_version = (
        args.previous
        or args.boss_only
        or args.rare_only
        or args.deck_only
        or args.routes_only
        or args.no_support
        or args.beyond_only
        or args.endgame
        or args.heart_relics
        or args.fight_cost
        or args.heart_draft
        or args.heart_elites
        or args.heart_bloom
        or args.spire_only
        or args.pre_heart
        or args.pre_summit
        or args.city_only
        or args.shop_only
    )
    if args.mode != "play" and (
        other_version
        or args.merged
        or args.split
        or args.learned_relics
        or args.no_credit
        or args.no_boss_search
    ):
        parser.error("ablation flags require play")
    if args.split and other_version:
        parser.error("--split requires the PR 3 policy")
    if args.mode == "collect" and args.target != 1:
        parser.error("collect only supports Act 1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [
        (args, range(i, min(i + args.batch, args.episodes)))
        for i in range(0, args.episodes, args.batch)
    ]
    wins = count = arrived = defeated = act4 = hearts = 0
    with (
        ProcessPoolExecutor(args.workers) as pool,
        gzip.open(args.output, "wt", encoding="utf8") as f,
    ):
        for rows in pool.map(batch, tasks):
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                wins += row.get("clear", False)
                count += 1
                arrived += "act1_boss" in row
                defeated += row.get("act1_boss_won", False)
                if args.target == 4:
                    act4 += row["act"] == 4
                    hearts += row["last_encounter"] == "The Heart"
            score = ""
            if args.mode != "collect":
                label = "Heart kills" if args.target == 4 else "clears"
                score = (
                    f", {wins} {label} ({wins / count:.2%})"
                    f", Act 1 boss wins {defeated}/{arrived} ({defeated / count:.2%} of starts)"
                )
            if args.target == 4:
                score += f", Act 4 entries {act4}, Heart fights {hearts}"
            print(f"{args.mode} A{args.level} {count} records{score}", flush=True)


if __name__ == "__main__":
    main()
