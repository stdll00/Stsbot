"""Fight the same Act II bosses with browser search, changing only Silent targets."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import silent_credit_eval as credit
from scripts.play_browser import NativeSearch, metadata
from scripts.seed_pages import bundle_students
from scripts.silent_ascent import OFFER_SCORES, Choices
from scripts.silent_battles import entrances, training_runs
from stsbot.a20.environment import Runs
from stsbot.a20.silent_boss import boss_release
from stsbot.a20.silent_lethal import TARGET
from stsbot.a20.tactics import SOURCE, VERB
from stsbot.cli import seed_value


def browser(game, folder):
    """Reset the browser's per-fight search budget for every arm and entrance."""
    bundle_students(folder)
    credit.initialize(folder, None)
    config = boss_release(credit.control, (2,))["search"]
    config.update(spearSearch=True, a0Heart=True)
    meta, bridge = metadata(game), NativeSearch(game)

    def new_policy():
        actor = credit.load(meta, "silent", folder, search=config, advance=bridge.advance)

        def choose(obs):
            answer = bridge.predict(actor, obs)
            return credit.selected(obs, answer), "keyGuard" in answer

        return choose

    return new_policy


def fight(game, entrance, enter, rule, *, policy=None, saved=None):
    """Generate or check a complete fight from the map choice and published priors."""
    game.env.load_episode(0, entrance)
    if game.step([enter])["terminated"][0]:
        raise ValueError("Invalid boss entrance")
    won = game.schema.col("events", "combat_won")
    actions, edits = [], []
    priors = {} if saved is None else {t: old for t, old, _ in saved["edits"]}
    for step in range(720):
        obs = {k: v[0] for k, v in game.observe().items()}
        if policy is not None:
            old, protected = policy(obs)
        else:
            if step >= len(saved["moves"]):
                raise ValueError("Incomplete fight")
            old = priors.get(step, saved["moves"][step])
            protected = False
        if not 0 <= old < len(obs["mask"]) or not obs["mask"][old]:
            raise ValueError("Illegal prior")
        move = old if protected else rule.choose(obs, old)
        if move != old:
            if (
                VERB[old] != "PLAY"
                or VERB[move] != "PLAY"
                or SOURCE[old] != SOURCE[move]
                or TARGET[old] == TARGET[move]
                or min(TARGET[old], TARGET[move]) < 0
            ):
                raise ValueError("Expected a different target on the same card")
            edits.append([step, int(old), int(move)])
        actions.append(int(move))
        result = game.step([move])
        victory = result["events"][0, won] > 0
        if victory or result["terminated"][0]:
            record = {"won": int(victory), "edits": edits, "moves": actions}
            if saved is not None and record != saved:
                raise ValueError("Changed target intervention or result")
            return record
    raise ValueError("Fight did not finish")


def tally(counts, control, candidate):
    if control["edits"]:
        raise ValueError("Unexpected target change in the control")
    matched = candidate == control
    if candidate["edits"]:
        at, prior, move = candidate["edits"][0]
        matched = (
            0 <= at < min(len(control["moves"]), len(candidate["moves"]))
            and control["moves"][:at] == candidate["moves"][:at]
            and control["moves"][at] == prior
            and candidate["moves"][at] == move
            and prior != move
        )
    if not matched:
        raise ValueError("The two arms diverged before the first target change")
    counts.update(
        fights=1,
        control=control["won"],
        targets=candidate["won"],
        gain=candidate["won"] > control["won"],
        loss=candidate["won"] < control["won"],
        changed=bool(candidate["edits"]),
        edits=len(candidate["edits"]),
    )


def compare(source, seed, output, folder, verify):
    rows = training_runs(source, seed, 1024, "wave4")
    game = Runs(1, 0, character="silent", ascension=0)
    rules = {p: Choices(game.schema, p) for p in ("wave4", "wave5")}
    fights = (
        entry
        for entry in entrances(game.schema, rows, 33)
        if entry[3] in ("Collector", "Automaton")
    )
    new_policy = None if verify else browser(game, folder)
    groups = defaultdict(Counter)
    if verify:
        with gzip.open(output, "rt", encoding="utf8") as data:
            saved = list(map(json.loads, data))
    records = []
    for i, (ep, row, t, boss) in enumerate(fights):
        if verify and i >= len(saved):
            raise ValueError("Missing battle")
        arms = {
            name: fight(
                game,
                ep,
                row["actions"][t],
                rule,
                policy=None if verify else new_policy(),
                saved=saved[i]["arms"][name] if verify else None,
            )
            for name, rule in rules.items()
        }
        records.append({"index": row["index"], "start": t, "boss": boss, "arms": arms})
        tally(groups[boss], arms["wave4"], arms["wave5"])
    if verify:
        if saved != records:
            raise ValueError("Changed training entrances or battle order")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        output.write_bytes(gzip.compress(body.encode(), mtime=0))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OFFER_SCORES)
    parser.add_argument("--seed", type=seed_value, default=681289)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Replay the recorded browser choices")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        counts = compare(args.source, args.seed, args.output, Path(tmp), args.verify)
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
