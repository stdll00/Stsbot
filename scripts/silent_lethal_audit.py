"""Audit one-action finishes on recorded Silent decisions, without rolling out a new policy."""

import argparse
import json
from collections import Counter
from pathlib import Path

from sts_env import replay_episodes

from scripts.ascension_replay import LIVE
from scripts.ascension_search import controls
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_lethal import make_lethal
from stsbot.a20.tactics import VERB


def audit(path):
    totals = Counter()
    cfg = config_for("silent", ascension=0)
    branch = Runs(1, 2026, character="silent", ascension=0)
    won = branch.schema.col("events", "combat_won")
    lost = branch.schema.col("events", "hp_lost")
    for row in controls(path, "silent", 0):
        seed = int(row["game_seed"])
        game = Runs(1, 2026, [seed], "silent", ascension=0)
        choose = make_lethal(game)
        actions = row["actions"]
        changes = 0
        for t, prior in enumerate(actions):
            obs = {k: v[0] for k, v in game.observe().items()}
            move = choose(obs, prior)
            if not obs["mask"][move] or not obs["mask"][prior]:
                raise ValueError("Illegal move")
            if move != prior:
                # The alternative's real RNG is only used to check the prediction offline.
                episode = replay_episodes(
                    cfg, [seed], actions, [0, len(actions)], [t], num_threads=1
                )[0][0]
                branch.env.load_episode(0, episode)
                outcome = branch.step([move])["events"][0]
                if not outcome[won] or outcome[lost]:
                    raise ValueError(f"Unconfirmed win at game {row['index']}, action {t}")
                changes += 1
                totals["confirmed"] += 1
                totals["replaced_potion"] += int(VERB[prior] == "USE_POTION")
            original = game.step([prior])
            if move != prior:
                totals["original_immediate_win"] += int(original["events"][0, won])
                totals["original_hp_lost"] += int(original["events"][0, lost])
                totals["original_death"] += int(
                    original["events"][0, game.schema.col("events", "death")]
                )
            if bool(original["terminated"][0]) != (t == len(actions) - 1):
                raise ValueError("Original replay ended at the wrong decision")
        totals["games"] += 1
        totals["games_with_changes"] += int(changes > 0)
        totals["decisions"] += len(actions)
        totals["changes"] += changes
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=LIVE / "silent-a0.jsonl.gz")
    print(json.dumps(audit(parser.parse_args().path), sort_keys=True))
