"""Keep the Silent from drawing only Escape Plan until the engine decision cap."""

import numpy as np

from .tactics import CARDS, SOURCE, VERB


class EscapePlanGuard:
    """Bound an otherwise unending draw cycle in very long Heart turns."""

    def __init__(self, schema):
        self.floor = schema.col("scalars", "floor")
        self.played = schema.col("scalars", "cards_played_this_turn")
        self.kind = schema.col("scalars", "decision_kind")
        self.combat = schema.code("decision_kind", "COMBAT_TURN")
        self.hand = schema.code("loc", "HAND")
        self.piles = [schema.code("loc", loc) for loc in ("DRAW", "DISCARD")]
        self.loc = schema.col("cards", "loc")
        self.pos = schema.col("cards", "pos")
        self.card = schema.col("cards", "card_id")
        self.escape = CARDS.index("Escape Plan")
        self.plays = np.flatnonzero(VERB == "PLAY")

    def __call__(self, obs):
        state = obs["scalars"]
        check = (
            (state[:, self.floor] == 56)
            & (state[:, self.kind] == self.combat)
            & (state[:, self.played] >= 32)
        )
        mask = None
        for i in np.flatnonzero(check):
            cards = obs["cards"][i]
            loc = cards[:, self.loc]
            cycle = np.isin(loc, self.piles)
            escape = cards[:, self.card] == self.escape
            if not cycle.any() or not escape[cycle].all():
                continue
            positions = cards[(loc == self.hand) & escape, self.pos]
            avoid = self.plays[np.isin(SOURCE[self.plays], positions)]
            legal = obs["mask"][i]
            if not legal[avoid].any() or legal.sum() == legal[avoid].sum():
                continue
            if mask is None:
                mask = obs["mask"].copy()
            mask[i, avoid] = 0
        return obs if mask is None else dict(obs, mask=mask)
