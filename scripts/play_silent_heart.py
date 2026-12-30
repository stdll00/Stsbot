"""Play from Neow with the fast deck policy and specialized A20H Act IV search."""

import argparse
from pathlib import Path

import torch
from sts_env import eval_seed

from scripts.ascension_replay import replay
from scripts.eval_silent_deck import DeckRunner, write_rows
from scripts.silent_copilot_policy import Policy
from stsbot.a20.silent_heart import HEART
from stsbot.a20.silent_shield import SilentShield
from stsbot.cli import seed_value


class HeartRunner(DeckRunner):
    """One live run. No checkpoint, preselected actions or archive needed."""

    def __init__(self, *, shield=False):
        super().__init__(1)
        self.policy = Policy(self.game, tactics=True, deck=True, heart=True)
        self.monster = self.game.schema.col("monsters", "monster_id")
        self.plans = []
        self.shield = SilentShield(self.game) if shield else None
        self.shield_plans = []

    def pause(self, obs, moves):
        super().pause(obs, moves)
        if not self.real[0]:
            return
        if HEART not in obs["monsters"][0, :, self.monster]:
            if self.shield is not None:
                view = {k: v[0] for k, v in obs.items()}
                plan = self.shield.plan(view, int(moves[0]))
                if plan is not None:
                    self.shield_plans.append(dict(step=len(self.slots[0].actions), **plan))
                    moves[0] = plan["pick"]
            return
        moves[0], _ = self.policy.suggest()
        if self.policy.last_heart_plan:
            self.plans.append(dict(step=len(self.slots[0].actions), **self.policy.last_heart_plan))


@torch.inference_mode()
def play(seed, index, *, shield=False):
    runner = HeartRunner(shield=shield)
    (row,) = runner.play([(index, int(eval_seed(seed, index)))])
    row.update(
        seed=seed,
        character="silent",
        deck_edits=runner.changes[index],
        heart_plans=runner.plans,
        variant="deck_shield_heart" if shield else "deck_heart",
    )
    if shield:
        row["shield_plans"] = runner.shield_plans
    replay(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=seed_value, required=True)
    parser.add_argument("--index", type=seed_value, required=True)
    parser.add_argument("--shield", action="store_true", help="Plan against Shield and Spear")
    args = parser.parse_args()
    torch.set_num_threads(1)
    row = play(args.seed, args.index, shield=args.shield)
    write_rows(args.output, [row])
    print({k: row[k] for k in ("game_seed", "outcome", "floor", "heart_killed", "hp", "decisions")})


if __name__ == "__main__":
    main()
