"""Choose a Silent reward by playing the deck through subsequent offers and fights."""

from dataclasses import dataclass

import numpy as np
from sts_env import train_seed

from .build import BOSSES
from .silent_forecast import HP_TRIGGERS
from .tactics import CARDS, RELICS, SOURCE, VERB

SINGLE_DRAW = ("blind_cards", "seeded_rewards")
MODES = ("rewards", "card_rng", *SINGLE_DRAW)
HORIZON = 6


def offer(obs, i, view):
    """Names and legal moves on a card screen, including the actual skip action."""
    actions, cards = [], []
    for action in np.flatnonzero(obs["mask"][i]):
        if VERB[action] == "SELECT_CARD":
            row = obs["cards"][i, SOURCE[action]]
            cards.append(CARDS[row[0]] + "+" * int(row[view.deck.up]))
        elif VERB[action] == "SKIP":
            cards.append("SKIP")
        else:
            continue
        actions.append(int(action))
    return actions, cards


@dataclass(frozen=True)
class Reward:
    floor: int
    actions: tuple[int, ...]
    cards: tuple[str, ...]
    prior: int  # index into actions
    sensitive: bool
    mode: str

    @property
    def target(self):
        return self.floor + HORIZON

    def draws(self, trials):
        if not 2 <= trials <= 16:
            raise ValueError("Expected 2 to 16 trials")
        return 1 if self.mode in SINGLE_DRAW else trials

    def sample(self, episode, step, j):
        world = episode.copy()
        if self.mode == "seeded_rewards":
            return world
        # The schedule depends only on public history. Swap just the card
        # stream to measure its effect in both sampled and fixed worlds.
        world.determinize(int(train_seed(918525, self.floor, 16 * step + j)))
        if self.mode == "card_rng":
            world.set_rng("cardRng", *episode.rng()["cardRng"])
        elif self.mode == "blind_cards":
            fixed = episode.copy()
            fixed.set_rng("cardRng", *world.rng()["cardRng"])
            return fixed
        return world

    def score(self, lines):
        """Prefer clearing the horizon, then supplies, then progress on failed draws."""
        cleared = sum(line["clear"] for line in lines)
        hp = 0 if self.sensitive else sum(line["hp"] for line in lines)
        reserve = hp + 6 * sum(line["potions"] for line in lines)
        progress = sum(line["floor"] for line in lines if not line["clear"])
        return cleared, reserve, progress

    def better(self, candidate, original):
        """A small HP difference alone is too noisy to override the actor."""
        a, b = self.score(candidate), self.score(original)
        if a[0] != b[0]:
            return a[0] > b[0]
        if a[0]:
            return a[1] - b[1] >= 5 * len(candidate)
        return a[2] - b[2] >= len(candidate)

    def shortlist(self, results, first):
        """Never compare an early exit with a challenger that received more draws."""
        scores = [self.score(line[:first]) for line in results]
        best = max(range(len(scores)), key=lambda k: (scores[k], k == self.prior))
        keep = [self.prior]
        if best != self.prior and self.better(results[best][:first], results[self.prior][:first]):
            keep.append(best)
        return keep

    def select(self, results, trials):
        n = self.draws(trials)
        first = min(n, 2)
        keep = self.shortlist(results, first)
        if len(keep) == 1:
            return self.prior
        other = keep[1]
        a, b = results[other], results[self.prior]
        if n > first and self.score(a[first:]) <= self.score(b[first:]):
            return self.prior
        return other if self.better(a, b) else self.prior


def decision(obs, i, view, prior, *, mode):
    """Only branch at a real, skippable card reward, outside combat."""
    if mode not in MODES:
        raise ValueError("Unknown reward mode")
    s = view.s
    state = obs["scalars"][i]
    floor = int(state[s["floor"]])
    if (
        state[s["decision_kind"]] != view.reward
        or state[s["ascension"]] != 20
        or not state[s["final_act"]]
        or state[s["obs_overflow"]]
        or not 1 <= floor < 50
    ):
        return None
    actions, cards = offer(obs, i, view)
    if prior not in actions or "SKIP" not in cards or len(actions) < 2:
        return None
    sensitive = any(RELICS[r] in HP_TRIGGERS for r in obs["relics"][i, :, 0] if r)
    sensitive |= floor < 16 and BOSSES[state[s["act_boss_id"]]] == "Hexaghost"
    return Reward(floor, tuple(actions), tuple(cards), actions.index(prior), sensitive, mode)


class RewardPanel:
    """One suspended real reward. Each branch plays future rewards with the frozen pilot."""

    def __init__(self, run, decision, trials, *, resume=True):
        self.run, self.decision, self.trials = run, decision, trials
        self.resume = resume
        self.n = decision.draws(trials)
        self.first = min(2, self.n)
        self.results = [[] for _ in decision.actions]
        self.pending = 0

    def tasks(self, start=0):
        d = self.decision
        keep = d.shortlist(self.results, self.first) if start else range(len(d.actions))
        stop = self.n if start else self.first
        root = self.run.snapshot()
        for j in range(start, stop):
            world = d.sample(root, len(self.run.actions), j)
            for k in keep:
                self.results[k].append({"offers": []})
                self.pending += 1
                yield world, d.actions[k], (self, k, j)

    def record_offer(self, k, j, obs, i, view, move):
        actions, cards = offer(obs, i, view)
        if move in actions:
            floor = int(obs["scalars"][i, view.s["floor"]])
            self.results[k][j]["offers"].append([floor, cards, actions.index(move)])

    def complete(self, k, j, floor, clear, hp, potions, ready):
        self.results[k][j].update(floor=floor, clear=clear, hp=hp, potions=potions)
        self.pending -= 1
        if self.pending:
            return
        d = self.decision
        if j < self.first < self.n and len(d.shortlist(self.results, self.first)) > 1:
            ready.extend(self.tasks(self.first))
            return
        pick = d.select(self.results, self.trials)
        self.run.rewards.append(
            {
                "step": len(self.run.actions),
                "floor": d.floor,
                "cards": list(d.cards),
                "choices": list(d.actions),
                "prior": d.prior,
                "pick": pick,
                "results": self.results,
            }
        )
        if self.resume:
            ready.appendleft((self.run.episode, d.actions[pick], self.run))
