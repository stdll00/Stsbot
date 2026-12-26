"""Compare deck and late-game decisions on matched Neow runs from ascension_live."""

import argparse
import gzip
import json
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sts_env import eval_seed, replay_games

from scripts.model_versions import check_versions, double_release, v17_model
from scripts.play_browser import play
from scripts.seed_pages import bundle_students
from stsbot.a20.characters import SEARCH_CHARACTERS
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.specialist import build
from stsbot.a20.tactics import CARDS, SOURCE, VERB

SILENT_TURNS = {"silent1": 1, "silent2": 2, "silent4": 4}
REMOVABLE = (
    "Normality",
    "Pain",
    "Regret",
    "Writhe",
    "Shame",
    "Doubt",
    "Decay",
    "Injury",
    "Parasite",
    "Clumsy",
)
START = {
    **dict.fromkeys(SILENT_TURNS, 50),
    "support": 0,
    "purge": 0,
    "rescue33": 33,
    "aligned": 54,
    "heart": 55,
    "both": 54,
    "boss": 50,
    "beam": 54,
    "tower": 50,
    "danger": 50,
    "double": 50,
    "combined": 50,
    "cycle": 0,
    "trim": 0,
}
BEAM = {"beam", "boss", "tower", "danger"}
DECK = {"cycle", "trim", "support"}
COUNTERS = ("searches", "changes", "key_assists", "rescues")


def variant(release, arm):
    if arm in ("double", "combined"):
        return dict(release, search=pair_release["search"])
    config = dict(release["search"])
    if arm in SILENT_TURNS:
        # Force the pair search on every Act 3 boss. This budget also applies on floor 55.
        config.update(threshold=1.01, turns=SILENT_TURNS[arm])
    if arm == "rescue33":
        config["city"] = dict(config["city"], minimum=0.0)
    if arm in ("heart", "both"):
        config["final"] = {"first": START[arm] + 1, "trials": 2, "turns": 2}
    return dict(release, search=config)


def reward_choice(obs, prior, deck_loc, trim, *, support=False):
    """Only override optional rewards. Preserve premium choices and incomplete observations."""
    state, cards = obs["scalars"], obs["cards"]
    if state[31] or VERB[prior] not in ("SKIP", "SELECT_CARD"):
        return prior
    deck = cards[cards[:, 1] == deck_loc]
    if deck[:, 3].sum() != state[33]:
        return prior
    owned = {CARDS[c[0]] for c in deck}
    legal = np.flatnonzero(obs["mask"])
    offers = {int(a): CARDS[cards[SOURCE[a], 0]] for a in legal if VERB[a] == "SELECT_CARD"}
    old = offers.get(prior)
    if support:
        targets = ("PiercingWail", "Backflip", "Well Laid Plans", "Calculated Gamble", "Acrobatics")
        keep = (
            "Adrenaline",
            "Terror",
            "Leg Sweep",
            "Blade Dance",
            "Noxious Fumes",
            "Footwork",
            "Corpse Explosion",
            "Catalyst",
            "After Image",
            "Wraith Form v2",
            "Glass Knife",
        )
        if not 8 <= state[3] <= 15 or old is None or old in targets or old in keep:
            return prior
        for want in targets:
            if want not in owned:
                for action, card in offers.items():
                    if card == want:
                        return action
        return prior
    core = ("TalkToTheHand", "Tantrum", "FearNoEvil", "Scrawl", "Vault", "Wallop")
    if old in core:
        return prior
    for want in ("MentalFortress", "Adaptation", "FearNoEvil", "InnerPeace"):
        if want in owned or (want == "InnerPeace" and "FearNoEvil" in owned):
            continue
        for action, card in offers.items():
            if card == want:
                return action
    keep = ("MentalFortress", "Adaptation", "InnerPeace", "Meditate", "Apotheosis")
    if trim and old and state[33] >= 16 and state[2] >= 2 and old not in keep:
        return next((int(a) for a in legal if VERB[a] == "SKIP"), prior)
    return prior


def reward_policy(arm, counts):
    def wrap(game, policy):
        deck = game.schema.code("loc", "DECK")
        reward = game.schema.code("decision_kind", "CARD_REWARD")

        def predict(obs):
            answer = policy(obs)
            if obs["scalars"][0] != reward or any(
                k in answer for k in ("guide", "search", "keyGuard")
            ):
                return answer
            prior = int(np.flatnonzero(obs["mask"])[np.argmax(answer["scores"])])
            action = reward_choice(obs, prior, deck, arm == "trim", support=arm == "support")
            if action != prior:
                counts["rewards"] += 1
                return {"guide": action}
            return answer

        return predict

    return wrap


def purge_policy(counts):
    """Try spending gold on a removable curse before other purchases through floor 32."""

    def wrap(game, policy):
        schema = game.schema
        shop = schema.code("decision_kind", "SHOP")
        select = schema.code("decision_kind", "DECK_SELECT")
        remove = schema.code("select_purpose", "REMOVE")
        purge = schema.code("option_kind", "SHOP_PURGE")
        deck = schema.code("loc", "DECK")
        pending = False

        def predict(obs):
            nonlocal pending
            state, cards = obs["scalars"], obs["cards"]
            if pending:
                pending = False
                if state[0] != select or state[20] != remove:
                    raise ValueError("No card removal screen after shop purge")
                choices = {
                    CARDS[cards[SOURCE[a], 0]]: int(a)
                    for a in np.flatnonzero(obs["mask"])
                    if VERB[a] == "SELECT_CARD"
                }
                for curse in REMOVABLE:
                    if curse in choices:
                        counts["purges"] += 1
                        return {"guide": choices[curse]}
                raise ValueError("No removable curse after shop purge")
            if state[0] == shop and state[3] < 33 and not state[31]:
                master = cards[cards[:, 1] == deck]
                if any(CARDS[c[0]] in REMOVABLE for c in master):
                    for a in np.flatnonzero(obs["mask"]):
                        if VERB[a] == "CHOOSE_OPTION" and obs["options"][SOURCE[a], 0] == purge:
                            pending = True
                            return {"guide": int(a)}
            return policy(obs)

        return predict

    return wrap


def beam_policy(arm, counts):
    """Replan each turn on resampled worlds, falling back to live outside combat."""

    def wrap(game, policy):
        _, search = build(game, ascent=True)
        search.adaptive = True
        search.width, search.depth = 6, 10
        active = np.ones(1, dtype=bool)

        def predict(obs):
            state = obs["scalars"]
            s = search.s
            act = state[s["act"]]
            if arm == "danger":
                # Leave ordinary turns to the policy. Reconsider a potentially fatal attack.
                eligible = not state[s["runic_dome"]] and (
                    state[s["incoming_max"]] >= state[s["hp"]] + state[s["block"]]
                )
            else:
                eligible = arm == "tower" or act == (3 if arm == "boss" else 4)
            if eligible and state[s["decision_kind"]] == search.combat:
                action = int(search.plan(active)[0])
                if action >= 0:
                    counts["beam"] += 1
                    return {"guide": action}
            return policy(obs)

        return predict

    return wrap


def align(policy, columns):
    """Map Spear and Heart to the policy's A20 floors without touching the engine."""
    act, floor, level = (columns.index(k) for k in ("act", "floor", "ascension"))

    def choose(obs):
        state = obs["scalars"]
        if state[act] == 4 and state[level] < 20:
            state = state.copy()
            state[floor] += 1
            obs = dict(obs, scalars=state)
        return policy(obs)

    return choose


def initialize(folder):
    global directory, load, releases, schema, pair_release
    directory = folder
    load = runpy.run_path(str(folder / "policy.py"))["load_policy"]
    manifest = check_versions()
    releases = {hero: v17_model(manifest, hero) for hero in manifest["models"]}
    pair_release = double_release(manifest, "watcher")
    schema = Runs(1, 0).schema


def load_aligned(meta, *args, **kwargs):
    return align(load(meta, *args, **kwargs), meta["columns"]["scalars"])


def entry(row, start_floor, schema):
    """Validate the recorded control and find its first decision at the fork."""
    actions = np.asarray(row["actions"], dtype=np.int32)
    size = len(actions)
    obs = schema.alloc_rows(size, tables=["scalars", "mask"])
    config = config_for(row["character"], ascension=row["ascension"])
    check = replay_games(
        config, [int(row["game_seed"])], actions, [0, size], None, obs, num_threads=1
    )
    if (
        check["status"][0]
        or check["t"][0] != size
        or not check["terminated"][0]
        or check["truncated"][0]
        or schema.enums["outcome"][check["outcome"][0]] != row["outcome"]
        or not obs["mask"][np.arange(size), actions].all()
    ):
        raise ValueError(f"Invalid control at index {row['index']}")
    positions = np.flatnonzero(obs["scalars"][:, schema.col("scalars", "floor")] == start_floor)
    if not len(positions):
        raise ValueError(f"Missing floor {start_floor} for index {row['index']}")
    return int(positions[0])


def reroll(job):
    row, arm = job
    hero, level = row["character"], row["ascension"]
    start = fork_floor(arm, level)
    if arm in ("double", "combined", "cycle", "trim") and hero != "watcher":
        raise ValueError("Expected Watcher for this trial")
    if (arm in SILENT_TURNS or arm in ("support", "purge", "rescue33")) and hero != "silent":
        raise ValueError("Expected Silent for this trial")
    if row["version"] != releases[hero]["version"]:
        raise ValueError("Control release differs from the current release")
    # Counters from the original play span the entire game and cannot be partitioned.
    result = {k: v for k, v in row.items() if k not in COUNTERS}
    result.update(arm=arm, prefix_length=len(row["actions"]), suffix_counters=None)
    if row["floor"] < start:
        return result
    length = entry(row, start, schema) if start else 0
    prefix = row["actions"][:length]
    extra = {"beam": 0} if arm in BEAM else {}
    kwargs = {"wrap": beam_policy(arm, extra)} if arm in BEAM else {}
    if arm in DECK:
        extra["rewards"] = 0
        kwargs["wrap"] = reward_policy(arm, extra)
    if arm == "purge":
        extra["purges"] = 0
        kwargs["wrap"] = purge_policy(extra)
    stats, moves = play(
        int(row["game_seed"]),
        variant(releases[hero], arm),
        directory,
        load_aligned if arm in ("aligned", "heart", "both", "combined") else load,
        hero,
        prefix=prefix,
        start_floor=start,
        ascension=level,
        **kwargs,
    )
    actions = [a for _, a in moves]
    if actions[:length] != prefix or stats["decisions"] != len(actions):
        raise ValueError("Divergent prefix or inconsistent decision count")
    counters = {k: stats.pop(k) for k in COUNTERS}
    result.update(
        stats, prefix_length=length, suffix_counters={**counters, **extra}, actions=actions
    )
    return result


def paired(before, after):
    if not before or [r["game_seed"] for r in before] != [r["game_seed"] for r in after]:
        raise ValueError("Missing or mismatched control")
    pairs = list(zip(before, after, strict=True))
    result = {
        "episodes": len(pairs),
        "rerolled": sum(b["suffix_counters"] is not None for _, b in pairs),
        "changed": sum(a["actions"] != b["actions"] for a, b in pairs),
    }
    for name, key in (("heart_reached", "heart_start_hp"), ("heart_killed", "heart_killed")):
        flags = [(bool(a[key]), bool(b[key])) for a, b in pairs]
        result[name] = {
            "control": sum(a for a, _ in flags),
            "candidate": sum(b for _, b in flags),
            "gained": flags.count((False, True)),
            "lost": flags.count((True, False)),
        }
    return result


def controls(path, hero, level):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    if not rows or len({r["game_seed"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate control game seeds")
    for i, row in enumerate(rows, rows[0]["index"]):
        if (
            row["index"] != i
            or row["seed"] != rows[0]["seed"]
            or int(row["game_seed"]) != int(eval_seed(row["seed"], i))
            or row["character"] != hero
            or row["ascension"] != level
            or row["illegal_actions"]
            or row["start_floor"]
            or len(row["actions"]) != row["decisions"]
            or "arm" in row
        ):
            raise ValueError(f"Inconsistent control at index {i}")
    return rows


def fork_floor(arm, level):
    return START[arm] + int(level == 20 and START[arm] >= 54)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, choices=range(21), nargs="+", required=True)
    parser.add_argument("--heroes", choices=SEARCH_CHARACTERS, nargs="+", default=["watcher"])
    parser.add_argument("--arms", choices=START, nargs="+", default=["aligned", "heart", "both"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bundle_students(folder)
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize, initargs=(folder,)
        ) as pool:
            for level in args.levels:
                for hero in args.heroes:
                    stem = f"{hero}-a{level}"
                    before = controls(args.input / f"{stem}.jsonl.gz", hero, level)
                    for arm in args.arms:
                        out = args.output / arm
                        out.mkdir(parents=True, exist_ok=True)
                        after = list(pool.map(reroll, ((r, arm) for r in before)))
                        report = dict(
                            character=hero,
                            ascension=level,
                            arm=arm,
                            start_floor=fork_floor(arm, level),
                            **paired(before, after),
                        )
                        with gzip.open(out / f"{stem}.jsonl.gz", "wt", encoding="utf8") as f:
                            for row in after:
                                print(json.dumps(row, separators=(",", ":")), file=f)
                        (out / f"{stem}.json").write_text(
                            json.dumps(report, indent=2) + "\n", encoding="utf8"
                        )
                        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
