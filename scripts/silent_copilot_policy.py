"""One live Silent game: raw student preferences and a guarded proposal."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from scripts.silent_ascent import Choices
from stsbot.a20.copilot_forecast import forecast
from stsbot.a20.refinement import RichEncoder
from stsbot.a20.silent_assist import SilentAssist
from stsbot.a20.silent_rescue import SilentRescue
from stsbot.a20.student import Student

MODEL = Path(__file__).resolve().parents[1] / "models/a20/silent/engines.npz"
PROFILE = "wave7"


class Policy:
    """Apply the existing wave7 strategy at the actual ascension of the live run."""

    def __init__(self, game, *, rescue=True):
        if game.character != "silent" or len(game.observe()["mask"]) != 1:
            raise ValueError("The copilot requires exactly one Silent run")
        self.game = game
        self.actor = Student.load(MODEL, "silent").eval()
        self.encode = self.actor.encoder(game.schema)
        self.raw = RichEncoder(game.schema, self.actor.character, self.actor.tactical)
        self.assist = SilentAssist(game.schema)
        self.rule = Choices(game.schema, PROFILE, ascension=game.ascension)
        self.rescue = SilentRescue(game, self._follow, ascension=game.ascension) if rescue else None
        digest = sha256(MODEL.read_bytes()).hexdigest()
        self.model_id = f"engines:{digest}/{PROFILE}/keys" + ("/rescue" if rescue else "")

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
        return forecast(self.game, proposal, self._follow)

    @torch.inference_mode()
    def suggest(self) -> tuple[int, dict[int, float]]:
        """Do not advance the run. Probabilities are raw, before policy overrides."""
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
            alternative = self.rescue.choose(obs, move)
            if not guard.restrict(obs, alternative):
                move = alternative
        if move not in probabilities or guard.restrict(obs, move):
            raise ValueError("Unsafe Silent copilot suggestion")
        return int(move), probabilities
