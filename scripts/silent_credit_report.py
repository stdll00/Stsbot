"""Compare paired Silent runs and verify the logged actions independently of the policy."""

import argparse
import gzip
import json
from pathlib import Path

from sts_env import eval_seed, replay_episodes

from scripts.ascension_replay import replay
from scripts.ascension_report import summary
from scripts.ascension_search import entry
from scripts.silent_credit_eval import ACTS, FORK, ROOT, VERSION, cleared, panel, stable
from scripts.silent_credit_fit import targets
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_credit import RewardView, recommend
from stsbot.cli import positive, seed_value


def verify_actions(row, game, policy):
    """Restore the real hidden state only after play, never to select a move."""
    actions = row["actions"]
    seed = int(row["game_seed"])
    config = config_for("silent", ascension=row["ascension"])
    view = RewardView(game.schema)
    won, lost = (game.schema.col("events", k) for k in ("combat_won", "hp_lost"))
    seen = set()
    for kind in ("cards", "lethal"):
        for t, old, new, *extra in row["interventions"].get(kind, []):
            if not 0 <= t < len(actions) or t in seen or new == old or actions[t] != new:
                raise ValueError(f"Invalid {kind} change at {row['index']}, step {t}")
            seen.add(t)
            episode = replay_episodes(
                config, [seed], actions, [0, len(actions)], [t], num_threads=1
            )[0][0]
            obs = episode.observation()
            if not obs["mask"][0, old] or not obs["mask"][0, new]:
                raise ValueError("Illegal alternative")
            if kind == "cards":
                offer = view.describe(obs, 0)
                if offer is None:
                    raise ValueError("Not a card offer")
                expected, gain = recommend(offer, old, policy)
                if new != expected or extra != [round(gain, 6)]:
                    raise ValueError("Card credit mismatch")
            else:
                game.env.load_episode(0, episode)
                result = game.step([new])["events"][0]
                if not result[won] or result[lost]:
                    raise ValueError(f"Unsafe finish at {row['index']}, step {t}")


def verify(cohorts, level, policy):
    game = Runs(1, 0, character="silent", ascension=level)
    terminal = (
        "act",
        "floor",
        "outcome",
        "heart_killed",
        "hp",
        "heart_start_hp",
        "heart_start_potions",
    )
    for i, base in enumerate(cohorts["live"]):
        seen = {}
        starts = {}
        for arm, rows in cohorts.items():
            row = rows[i]
            actions = tuple(row["actions"])
            if arm in FORK:
                floor = FORK[arm]
                if floor not in starts:
                    starts[floor] = (
                        entry(base, floor, game.schema)
                        if base["floor"] >= floor
                        else len(base["actions"])
                    )
                t = starts[floor]
                if row["actions"][:t] != base["actions"][:t]:
                    raise ValueError(f"Prefix changed before floor {floor}")
            stats = tuple(row[k] for k in terminal)
            if actions not in seen:
                replay(row)
                seen[actions] = stats
            elif stats != seen[actions]:
                raise ValueError("Different results for identical moves")
            verify_actions(row, game, policy)


def metrics(arm, rows, before):
    record = summary("silent-credit", arm, rows, before)
    record["changed_games"] = sum(
        r["actions"] != b["actions"] for r, b in zip(rows, before, strict=True)
    )
    for floor in (33, 50):
        record[f"f{floor}"] = sum(r["floor"] >= floor for r in rows)
    for kind in ("lethal", "cards"):
        counts = [len(r["interventions"].get(kind, [])) for r in rows]
        record[kind] = sum(counts)
        record[kind + "_games"] = sum(n > 0 for n in counts)
    return record


def card_swings(before, rows):
    """Identify the changed reward only when it is the sole policy intervention."""
    swings = []
    level = before[0]["ascension"]
    view = RewardView(Runs(1, 0, character="silent", ascension=level).schema)
    for base, row in zip(before, rows, strict=True):
        changes = row["interventions"]["cards"]
        if not changes:
            if base["actions"] != row["actions"]:
                raise ValueError("Unexplained change in paired run")
            continue
        t, prior, action, _ = changes[0]
        if base["actions"][:t] != row["actions"][:t] or base["actions"][t] != prior:
            raise ValueError("Diverged before the first card change")
        delta = cleared(row) - cleared(base)
        if not delta:
            continue
        event = {"index": row["index"], "changes": len(changes), "delta_clear": delta}
        if len(changes) == 1:
            obs = replay_episodes(
                config_for("silent", ascension=level),
                [int(row["game_seed"])],
                row["actions"],
                [0, len(row["actions"])],
                [t],
                num_threads=1,
            )[0][0].observation()
            offer = view.describe(obs, 0)

            labels = {
                move: (name or "skip") + ("+" if up else "")
                for move, name, up in zip(
                    offer["choices"], offer["names"], offer["up"], strict=True
                )
            }
            event.update(floor=offer["floor"], before=labels[prior], after=labels[action])
        swings.append(event)
    return swings


def repeated(root, credit, seed, repeats):
    """Count paired clears for each first override. Worlds within a run are correlated."""
    changed = [r for r in credit if r["interventions"]["cards"]]
    cases = []
    with gzip.open(root / "audit.jsonl.gz", "rt", encoding="utf8") as stream:
        for row, run in zip(map(json.loads, stream), changed, strict=True):
            t, old, new, _ = run["interventions"]["cards"][0]
            i = run["index"]
            if (row["parent"], row["step"], row["prior"], row["chosen"]) != (i, t, old, new):
                raise ValueError("Mismatched audit offer")
            j, k = (row["choices"].index(a) for a in (old, new))
            pairs = []
            if len(row["worlds"]) != repeats:
                raise ValueError("Incomplete audit")
            for m, world in enumerate(row["worlds"]):
                if int(world["seed"]) != eval_seed(seed, i * repeats + m):
                    raise ValueError("Mismatched audit world")
                y = targets(dict(row, worlds=[world]))[:, 2]
                pairs.append((int(y[j]), int(y[k])))
            cases.append(
                {
                    "index": i,
                    "floor": row["floor"],
                    "prior": row["names"][j] or "skip",
                    "chosen": row["names"][k] or "skip",
                    "gain": pairs.count((0, 1)),
                    "loss": pairs.count((1, 0)),
                    "both_clear": pairs.count((1, 1)),
                    "both_fail": pairs.count((0, 0)),
                }
            )
    return {
        "seed": seed,
        "repeats": repeats,
        "offers": len(cases),
        "totals": {
            key: sum(r[key] for r in cases) for key in ("gain", "loss", "both_clear", "both_fail")
        },
        "cases": cases,
    }


def report(root, seed, n, level=0, check=False, city_only=False):
    arms = ("live", "city") if city_only else ACTS
    weights = None if city_only else json.loads((root / "policy.json").read_text(encoding="utf8"))
    cohorts = {arm: panel(root, arm, level, seed, n, weights) for arm in arms}
    if check:
        verify(cohorts, level, weights)
    comparisons = {arm: metrics(arm, rows, cohorts["live"]) for arm, rows in cohorts.items()}
    if city_only:
        return {"version": VERSION, "vs_live": comparisons}
    return {
        "version": VERSION,
        "promotion": stable(cohorts["combined"]),
        "vs_live": comparisons,
        "vs_combat": metrics("combined", cohorts["combined"], cohorts["combat"]),
        "card_swings": {
            "credit_vs_live": card_swings(cohorts["live"], cohorts["credit"]),
            "combined_vs_combat": card_swings(cohorts["combat"], cohorts["combined"]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--seed", type=seed_value, default=681205)
    parser.add_argument("--episodes", type=positive, default=256)
    parser.add_argument("--level", type=int, choices=range(21), default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--city-only", action="store_true", help="Check the Act II replication panel"
    )
    parser.add_argument("--save", type=Path)
    parser.add_argument("--audit-seed", type=seed_value)
    parser.add_argument("--repeats", type=positive, default=16)
    args = parser.parse_args()
    result = report(args.output, args.seed, args.episodes, args.level, args.verify, args.city_only)
    if args.audit_seed is not None:
        if args.level != 0 or args.city_only:
            parser.error("Repeated reward audit uses the full A0 comparison")
        weights = json.loads((args.output / "policy.json").read_text(encoding="utf8"))
        credit = panel(args.output, "credit", 0, args.seed, args.episodes, weights)
        result["audit"] = repeated(args.output, credit, args.audit_seed, args.repeats)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.save is not None:
        args.save.write_text(text + "\n", encoding="utf8")
    else:
        print(text)
