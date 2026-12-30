"""Play an A20H seed from Neow with the fast deck policy and switch at the Heart."""

import argparse
from pathlib import Path

import torch
from sts_env import eval_seed

from scripts.ascension_replay import replay
from scripts.eval_silent_deck import DeckRunner, write_rows
from scripts.silent_copilot_policy import Policy
from stsbot.a20.silent_heart import HEART
from stsbot.cli import seed_value


class HeartRunner(DeckRunner):
    """One live run. No checkpoint, preselected actions or archive needed."""

    def __init__(self):
        super().__init__(1)
        self.policy = Policy(self.game, tactics=True, deck=True, heart=True)
        self.monster = self.game.schema.col("monsters", "monster_id")
        self.plans = []

    def pause(self, obs, moves):
        super().pause(obs, moves)
        if not self.real[0] or HEART not in obs["monsters"][0, :, self.monster]:
            return
        moves[0], _ = self.policy.suggest()
        if self.policy.last_heart_plan:
            self.plans.append(dict(step=len(self.slots[0].actions), **self.policy.last_heart_plan))


@torch.inference_mode()
def play(seed, index):
    runner = HeartRunner()
    (row,) = runner.play([(index, int(eval_seed(seed, index)))])
    row.update(
        seed=seed,
        character="silent",
        deck_edits=runner.changes[index],
        heart_plans=runner.plans,
        variant="deck_heart",
    )
    replay(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--index", type=seed_value, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    row = play(args.seed, args.index)
    write_rows(args.output, [row])
    print({k: row[k] for k in ("game_seed", "outcome", "floor", "heart_killed", "hp", "decisions")})


if __name__ == "__main__":
    main()
