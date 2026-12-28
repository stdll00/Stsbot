"""Evaluate the new Silent route policies with the same online search as the browser."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from sts_env import eval_seed

from scripts import silent_credit_eval as credit
from scripts.ascension_search import entry
from scripts.play_browser import metadata, parse_seed, play
from scripts.seed_pages import bundle_students
from scripts.silent_ascent import A0_PRESETS, MAP_PRESETS, RESERVE_PRESETS, TEMPO_PRESETS, Choices
from stsbot.a20.silent_boss import boss_release
from stsbot.cli import positive, seed_value


def setup(folder, params):
    credit.initialize(folder, None)
    global gains
    gains = params


def make_rescue(game, load, folder, *, ascension=0):
    from stsbot.a20.silent_rescue import SilentRescue

    # No nested search from simulated states. The caller has already
    # decided the first action using the complete online policy.
    follow = load(metadata(game), "silent", folder)
    return SilentRescue(game, lambda obs: credit.selected(obs, follow(obs)), ascension=ascension)


def make_tempo(game, load, folder):
    from stsbot.a20.silent_tempo import TimeEaterSearch

    follow = load(metadata(game), "silent", folder)

    def select(batch):
        moves = []
        for i in range(len(batch["mask"])):
            obs = {k: v[i] for k, v in batch.items()}
            moves.append(credit.selected(obs, follow(obs)))
        return moves

    return TimeEaterSearch(game, select)


def run(job):
    arm, level, seed, index, before = job
    return play_candidate(arm, level, seed, index, int(eval_seed(seed, index)), before)


def play_candidate(arm, level, seed, index, game_seed, before=None):
    profile = arm.removeprefix("climb-").split("_")
    release = boss_release(credit.control, (2,))
    if set(A0_PRESETS) & set(profile):
        release["search"]["a0Heart"] = True
        if level:
            release["search"]["silentAscension"] = level
    if "elite" in profile:
        release["search"]["eliteSearch"] = {"threshold": 1.01, "turns": 2, "trials": 2}
        profile.remove("elite")
    if "spear" in profile:
        release["search"]["spearSearch"] = True
        profile.remove("spear")
    counts = {"moves": [], "elite_searches": 0}
    extra = next((k for k in ("rescue", "tempo") if k in profile), None)
    if extra:
        profile.remove(extra)
        counts[extra] = []
    if set(RESERVE_PRESETS).intersection(profile):
        counts["combat"] = []
    prefix = []
    if before is not None:
        if before["floor"] < 34:
            return dict(before, variant=arm, interventions=counts)
        prefix = before["actions"][: entry(before, 34, credit.schema)]

    def wrap(game, policy):
        rule = Choices(game.schema, "_".join(profile) or "base", gains, ascension=level)
        fallback = None
        if extra == "rescue":
            fallback = make_rescue(game, credit.load, credit.directory, ascension=level)
        elif extra == "tempo":
            fallback = make_tempo(game, credit.load, credit.directory)
        step = len(prefix)
        floor = game.schema.col("scalars", "floor")

        def choose(obs):
            nonlocal step
            t = step
            step += 1
            answer = policy(obs)
            if "trials" in answer.get("search", {}) and 35 <= obs["scalars"][floor] < 49:
                counts["elite_searches"] += 1
            if "keyGuard" in answer:
                return answer
            old = credit.selected(obs, answer)
            if rule.reserve:
                mask = rule.reserve.restrict(obs, old)
                if mask is not None:
                    view = dict(obs, mask=mask)
                    retry = policy(view)
                    move = credit.selected(view, retry)
                    if not mask[move] or rule.guard.restrict(obs, move):
                        raise ValueError("Invalid potion replacement")
                    counts["combat"].append([t, old, move])
                    return {"guide": move}
            move = rule.choose(obs, old)
            if fallback:
                safe = fallback.choose(obs, move)
                if safe != move and not rule.guard.restrict(obs, safe):
                    # Log only the final override. This also covers a
                    # fallback that restores the original browser choice.
                    counts[extra].append([t, int(move), int(safe)])
                    if extra == "rescue":
                        return {"rescue": {"action": int(safe)}}
                    return {"guide": int(safe)}
            if move != old:
                counts["moves"].append([t, old, move])
                return {"guide": move}
            return answer

        return choose

    stats, moves = play(
        game_seed,
        release,
        credit.directory,
        credit.load,
        "silent",
        ascension=level,
        prefix=prefix,
        start_floor=34,
        wrap=wrap,
    )
    return dict(
        character="silent",
        seed=seed,
        index=index,
        game_seed=str(game_seed),
        variant=arm,
        interventions=counts,
        actions=[a for _, a in moves],
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile",
        nargs="?",
        default="a0_spear",
        help="A0 presets: "
        + ", ".join(A0_PRESETS)
        + ". Append _rescue for threatened turns or _tempo for Time Eater on "
        + ", ".join(TEMPO_PRESETS)
        + ". Add _spear for Shield and Spear search"
        + " (default: a0_spear)",
    )
    parser.add_argument(
        "--game",
        type=parse_seed,
        help="Compare a single browser seed on A0 without writing evaluation data",
    )
    parser.add_argument("--seed", type=seed_value, default=681205)
    parser.add_argument("--episodes", type=positive, default=256)
    parser.add_argument("--workers", type=positive, default=8)
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="Start at A0, moving up one level only after stable Act III clears. "
        "Supported A0 presets: " + ", ".join(MAP_PRESETS) + " (optional _rescue and _spear)",
    )
    parser.add_argument(
        "--through",
        type=int,
        choices=range(1, 21),
        help="Stop the ladder after this ascension even if the promotion test passes",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.game is not None and args.ladder:
        parser.error("A single game cannot qualify a policy for promotion")
    if args.through is not None and not args.ladder:
        parser.error("--through requires --ladder")
    parts = args.profile.split("_")
    preset = bool(set(parts) & set(A0_PRESETS))
    if args.output is None:
        args.output = Path("runs/silent-a0") if preset else credit.ROOT
    base = args.profile.removesuffix("_spear")
    if "tempo" in parts and base.removesuffix("_tempo") not in TEMPO_PRESETS:
        parser.error("Use _tempo after one of " + ", ".join(TEMPO_PRESETS))
    if preset and base.removesuffix("_rescue").removesuffix("_tempo") not in A0_PRESETS:
        parser.error("Use a single A0 preset with optional _rescue or _tempo, then _spear")
    if "rescue" in parts and not preset:
        parser.error("Rescue requires an A0 preset")
    if preset and args.ladder and base.removesuffix("_rescue") not in MAP_PRESETS:
        parser.error("This preset is only evaluated on A0")
    allowed = {
        *A0_PRESETS,
        "rescue",
        "tempo",
        "route",
        "rest",
        "key",
        "draft",
        "planned",
        "spear",
        "potion",
        "relic",
        "elite",
        "base",
        "craft",
        "fitted",
        "scaling",
        "finisher",
    }
    if not set(parts) <= allowed or len(parts) != len(set(parts)):
        parser.error("Expected a combination of " + ", ".join(sorted(allowed)))
    if len({"route", "rest", "key"} & set(parts)) > 1:
        parser.error("Only one route policy can be active")
    if len({"draft", "scaling", "planned"} & set(parts)) > 1:
        parser.error("Choose only one card reward policy")
    for first, second in (("craft", "fitted"), ("potion", "finisher")):
        if {first, second} <= set(parts):
            parser.error(f"Choose only one of {first} and {second}")
    arm = "climb-" + args.profile
    params = (
        json.loads((args.output / "relic_scores.json").read_text(encoding="utf8"))["values"]
        if "relic" in args.profile
        else None
    )
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        bundle_students(folder)
        if args.game is not None:
            setup(folder, params)
            baseline, _ = play(
                args.game, credit.control, folder, credit.load, "silent", ascension=0
            )
            candidate = play_candidate(arm, 0, None, None, args.game)
            if preset:
                for stats in (candidate, baseline):
                    stats["act3_clear"] = credit.cleared(stats)
            for key in ("index", "seed", "character", "game_seed", "actions"):
                candidate.pop(key)
            print(
                json.dumps(
                    {"game_seed": str(args.game), "live": baseline, "candidate": candidate},
                    indent=2,
                )
            )
            return
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=setup, initargs=(folder, params)
        ) as pool:
            for level in range((args.through or 20) + 1):
                rows = credit.evaluate(
                    pool,
                    args,
                    None,
                    level,
                    arm,
                    run_game=run,
                    parent="city" if args.profile == "elite" else None,
                )
                gate = credit.stable(rows)
                print(
                    arm,
                    f"A{level}",
                    gate,
                    "Act III",
                    sum(r["act"] >= 3 for r in rows),
                    "floor 50",
                    sum(r["floor"] >= 50 for r in rows),
                    "Heart kills",
                    sum(r["heart_killed"] for r in rows),
                    flush=True,
                )
                if not args.ladder or not gate["promote"]:
                    break


if __name__ == "__main__":
    main()
