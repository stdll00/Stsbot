"""Attribute Time Eater outcomes to individual public overrides after evaluation.

For override i, the two branches have the same prefix and use the regular
browser policy thereafter. The outcome after changing i is the outcome
before changing i+1. Verify the common segments, then reuse that outcome.
Only this offline analysis restores actual draws from the completed runs.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sts_env import replay_episodes

from scripts import silent_credit_eval as credit
from scripts.play_browser import NativeSearch, metadata
from scripts.seed_pages import bundle_students
from scripts.silent_ascent import Choices
from scripts.silent_ascent_eval import TEMPO_PRESETS, make_tempo
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_boss import boss_release
from stsbot.a20.silent_plans import label
from stsbot.a20.silent_tempo import CLOCK, _power
from stsbot.cli import positive, seed_value


def assign(records, before, after):
    """Attach the next prefix's outcome. Every distinct encounter counts once."""
    if not records or records[0]["original_win"] != before:
        raise ValueError("Control fight disagrees with the recorded result")
    for i, record in enumerate(records):
        new = records[i + 1]["original_win"] if i + 1 < len(records) else after
        record["changed_win"] = new
        record["credit"] = new - record["original_win"]


class Replay:
    def __init__(self, folder, profile):
        bundle_students(folder)
        credit.initialize(folder, None)
        self.game = Runs(1, 0, character="silent", ascension=0)
        self.bridge = NativeSearch(self.game)
        release = boss_release(credit.control, (2,))
        release["search"].update(spearSearch=True, a0Heart=True)
        self.policy = credit.load(
            metadata(self.game),
            "silent",
            folder,
            search=release["search"],
            advance=self.bridge.advance,
        )
        self.rule = Choices(self.game.schema, profile)
        self.tempo = make_tempo(self.game, credit.load, folder)
        self.win = self.game.schema.col("events", "combat_won")

    def restore(self, row, step):
        if not 0 < step < len(row["actions"]):
            raise ValueError("Invalid intervention step")
        prefix = row["actions"][:step]
        states, _ = replay_episodes(
            config_for("silent", ascension=0),
            [int(row["game_seed"])],
            prefix,
            [0, step],
            [step - 1],
            num_threads=1,
        )
        if states[0] is None:
            raise ValueError("Invalid combat prefix")
        self.game.env.load_episode(0, states[0])
        if self.advance(prefix[-1]) is not None:
            raise ValueError("Combat ended before an override")

    def view(self):
        return {k: v[0] for k, v in self.game.observe().items()}

    def regular(self, obs):
        answer = self.bridge.predict(self.policy, obs)
        prior = credit.selected(obs, answer)
        return prior if "keyGuard" in answer else self.rule.choose(obs, prior)

    def advance(self, action):
        result = self.game.step([action])
        if result["events"][0, self.win]:
            return 1
        if result["terminated"][0]:
            return 0
        return None

    def finish(self, first):
        result = self.advance(first)
        while result is None:
            result = self.advance(self.regular(self.view()))
        return result

    def audit(self, control, candidate):
        if control["game_seed"] != candidate["game_seed"]:
            raise ValueError("Unpaired games")
        changes = candidate["interventions"]["tempo"]
        actions = candidate["actions"]
        if not changes:
            if control["actions"] != actions or credit.cleared(control) != credit.cleared(
                candidate
            ):
                raise ValueError("Unexplained difference without a tempo override")
            return []
        first = changes[0][0]
        if (
            actions[:first] != control["actions"][:first]
            or control["actions"][first] != changes[0][1]
        ):
            raise ValueError("The first change must be the logged override")
        records = []
        self.restore(candidate, first)
        cursor = first
        for step, old, new in changes:
            if step < cursor:
                raise ValueError("Expected ordered, distinct overrides")
            while cursor < step:
                move = self.regular(self.view())
                if actions[cursor] != move or self.advance(move) is not None:
                    raise ValueError("Unexplained change between two overrides")
                cursor += 1
            obs = self.view()
            if (
                old == new
                or self.regular(obs) != old
                or actions[step] != new
                or self.tempo.choose(obs, old) != new
                or self.rule.guard.restrict(obs, new)
            ):
                raise ValueError("The public decisions do not reproduce the logged change")
            batch = self.game.observe()
            record = {
                "index": candidate["index"],
                "step": step,
                "turn": int(obs["scalars"][self.tempo.s["turn"]]),
                "clock": int(_power(obs["powers"], CLOCK)),
                "old": label(batch, old),
                "new": label(batch, new),
                "original_win": self.finish(old),
            }
            records.append(record)
            self.restore(candidate, step)
            won = self.advance(new)
            cursor = step + 1
            if won is not None and step != changes[-1][0]:
                raise ValueError("Extra changes after the end of the fight")
        while won is None:
            move = self.regular(self.view())
            if actions[cursor] != move:
                raise ValueError("Unexplained change after the final override")
            won = self.advance(move)
            cursor += 1
        if won != credit.cleared(candidate):
            raise ValueError("Candidate result differs from the replay")
        assign(records, int(credit.cleared(control)), won)
        return records


def summarize(rows):
    def count(records):
        return {
            "decisions": len(records),
            "gains": sum(r["credit"] > 0 for r in records),
            "losses": sum(r["credit"] < 0 for r in records),
        }

    actions = sorted({r["new"] for r in rows})
    return {
        **count(rows),
        "fights": len({r["index"] for r in rows}),
        "by_action": {a: count([r for r in rows if r["new"] == a]) for a in actions},
        "by_clock": {str(k): count([r for r in rows if r["clock"] == k]) for k in (9, 10)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("experiments/silent-wave"))
    p.add_argument("--profile", choices=TEMPO_PRESETS, default="wave4")
    p.add_argument("--seed", type=seed_value, required=True)
    p.add_argument("--episodes", type=positive, default=256)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.suffix != ".json":
        p.error("Save credit to a JSON file")
    control, candidate = (
        credit.panel(
            args.root, f"climb-{args.profile}{suffix}_spear", 0, args.seed, args.episodes, None
        )
        for suffix in ("", "_tempo")
    )
    rows = []
    with TemporaryDirectory() as temp:
        replay = Replay(Path(temp), args.profile)
        for i, pair in enumerate(zip(control, candidate, strict=True), 1):
            rows.extend(replay.audit(*pair))
            if i % 32 == 0:
                print("games", i, "overrides", len(rows), flush=True)
    summary = summarize(rows)
    data = {
        "seed": args.seed,
        "profile": args.profile,
        "games": len(control),
        "summary": summary,
        "records": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(summary["gains"], summary["losses"], "across", summary["fights"], "changed fights")


if __name__ == "__main__":
    main()
