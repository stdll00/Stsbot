"""One live Silent game: raw student preferences and a guarded proposal."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from scripts.silent_ascent import Choices
from stsbot.a20 import silent_deck
from stsbot.a20.copilot_forecast import forecast
from stsbot.a20.copilot_strategy import pivot, tactical_pick
from stsbot.a20.copilot_tactics import FightTactics
from stsbot.a20.refinement import RichEncoder
from stsbot.a20.silent_assist import SilentAssist
from stsbot.a20.silent_heart import SilentHeart
from stsbot.a20.silent_rescue import SilentRescue
from stsbot.a20.silent_shield import SilentShield
from stsbot.a20.student import Student

MODEL = Path(__file__).resolve().parents[1] / "models/a20/silent/engines.npz"
PROFILE = "wave7"
TACTICS_ID = "/tactics-v1"
DECK_ID = "/deck-v1"
HEART_ID = "/heart-v1"
SHIELD_ID = "/shield-v1"


class Policy:
    """Apply the existing wave7 strategy at the actual ascension of the live run."""

    def __init__(self, game, *, rescue=True, tactics=False, deck=False, heart=False, shield=False):
        if game.character != "silent" or len(game.observe()["mask"]) != 1:
            raise ValueError("The copilot requires exactly one Silent run")
        if deck and game.ascension != 20:
            raise ValueError("Deck mode requires an A20 run")
        if heart and game.ascension != 20:
            raise ValueError("Heart mode requires an A20 run")
        if shield and game.ascension != 20:
            raise ValueError("Shield mode requires an A20 run")
        self.game = game
        self.actor = Student.load(MODEL, "silent").eval()
        self.encode = self.actor.encoder(game.schema)
        self.raw = RichEncoder(game.schema, self.actor.character, self.actor.tactical)
        self.assist = SilentAssist(game.schema)
        self.rule = Choices(game.schema, PROFILE, ascension=game.ascension)
        self.rescue = SilentRescue(game, self._follow, ascension=game.ascension) if rescue else None
        self.tactics = FightTactics(game, self._batch_follow, self.rule) if tactics else None
        self.deck = silent_deck.SilentDeck(game.schema) if deck else None
        self.shield = SilentShield(game) if shield else None
        self.heart = SilentHeart(game, self._batch_follow) if heart else None
        self.last_shield_plan = None
        self.last_heart_plan = None
        self.last_deck_edit = None
        self.last_plan = None
        self.reward_prior = None
        digest = sha256(MODEL.read_bytes()).hexdigest()
        self.model_id = f"engines:{digest}/{PROFILE}/keys" + ("/rescue" if rescue else "")
        if tactics:
            self.model_id += TACTICS_ID
        if deck:
            self.model_id += DECK_ID
        if heart:
            self.model_id += HEART_ID
        if shield:
            self.model_id += SHIELD_ID

    def _batch_follow(self, obs):
        x = self.encode(obs)
        scores, _ = self.actor(x)
        # Equivalent copies can change order with batch size.
        top = (scores >= scores.max(1, keepdim=True).values - 1e-5).int().argmax(1)
        return x.engine_actions(top)

    def _scores(self, obs, *, raw=False):
        batch = {k: v[None] for k, v in obs.items()}
        x = self.raw(batch) if raw else self.encode(batch)
        logits, _ = self.actor(x)
        valid = x.actions[0] >= 0
        ids = x.actions[0, valid]
        scores = logits[0, valid]
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite Silent student scores")
        return ids, scores

    def _follow(self, obs):
        # Plain model for a sampled combat continuation. Never nest a search.
        ids, scores = self._scores(obs)
        return int(ids[scores.argmax()])

    @torch.inference_mode()
    def preview(self, proposal):
        """Sample the public turn without running a nested search."""
        return forecast(self.game, proposal, self._follow, check_block=self.tactics is not None)

    @torch.inference_mode()
    def suggest(self) -> tuple[int, dict[int, float]]:
        """Do not advance the run. Probabilities are raw, before policy overrides."""
        self.last_deck_edit = None
        self.last_shield_plan = None
        self.last_heart_plan = None
        self.last_plan = None
        self.reward_prior = None
        batch = self.game.observe()
        obs = {k: v[0] for k, v in batch.items()}
        legal = np.flatnonzero(obs["mask"])
        if len(legal) == 1:
            only = int(legal[0])
            return only, {only: 1.0}
        ids, scores = self._scores(obs)
        move = int(ids[scores.argmax()])
        # The embedded guide can narrow the mask to one card. Keep its
        # proposal, but never report that forced pick as 100% ML confidence.
        if len(ids) != len(legal):
            ids, scores = self._scores(obs, raw=True)
        probabilities = dict(zip(ids.tolist(), scores.double().softmax(0).tolist()))
        if probabilities.keys() != set(legal):
            raise ValueError("Student and engine disagree on legal moves")
        if self.assist.eligible(batch)[0]:
            move, _ = self.assist.choose(obs, move, "combined")
        guard = self.rule.guard
        change = guard.restrict(obs, move)
        if change is not None:
            move = self._follow(dict(obs, mask=change[1]))
        mask = self.rule.reserve.restrict(obs, move)
        if mask is not None:
            retry = self._follow(dict(obs, mask=mask))
            if not guard.restrict(obs, retry):
                move = retry
        if self.rule.eligible(batch)[0]:
            move = self.rule.choose(obs, move)
        if self.rescue is not None:
            self.rescue.through_retain = (
                self.tactics is not None and obs["scalars"][guard.s["act"]] <= 2
            )
            alternative = self.rescue.choose(obs, move)
            if not guard.restrict(obs, alternative):
                move = alternative
        if self.tactics is not None:
            plan = pivot(obs, self.game.schema, move)
            if plan:
                self.reward_prior = int(move)
                move = tactical_pick(plan)
            else:
                self.last_plan = self.tactics.compare(obs, move, probabilities)
                if self.last_plan:
                    move = self.last_plan["pick"]
        if self.deck is not None:
            self.last_deck_edit = self.deck.review(obs, int(move))
            if self.last_deck_edit is not None:
                # Strategy compares the original wave7 decision; the deck edit
                # separately records the recommendation after optional tactics.
                if self.reward_prior is None and obs["scalars"][
                    self.rule.kind
                ] == self.game.schema.code("decision_kind", "CARD_REWARD"):
                    self.reward_prior = int(move)
                move = self.last_deck_edit["proposal"]
        if self.shield is not None:
            self.last_shield_plan = self.shield.plan(obs, int(move))
            if self.last_shield_plan is not None:
                move = self.last_shield_plan["pick"]
        if self.heart is not None:
            self.last_heart_plan = self.heart.plan(obs, int(move))
            if self.last_heart_plan is not None:
                move = self.last_heart_plan["pick"]
        if move not in probabilities or guard.restrict(obs, move):
            raise ValueError("Unsafe Silent copilot suggestion")
        return int(move), probabilities
