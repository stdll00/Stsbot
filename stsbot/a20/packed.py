"""The student's greedy choice without scoring the padding between legal moves."""

import torch
from torch.nn import functional as F

from .student import Choices

REWARD = 27 + 10  # the column of the card reward screen, see refinement.Draft


class PackedGreedy:
    """Pick like ``student(x)[0].argmax(1)``, except for rounding between copies of a card.

    Rollouts mix states with 2 and 30 legal moves. Student.forward scores the padded
    rectangle, here every layer over the moves only runs on the legal rows.
    """

    def __init__(self, student):
        self.student = student
        # The other optional heads replace scores through the padded layout.
        self.supported = student.refine is not None and not (
            student.city or student.guide or student.pattern_policy
        )

    @torch.inference_mode()
    def __call__(self, x):
        m = self.student
        if not self.supported:
            return m(x)[0].argmax(1)
        legal = x.actions >= 0
        rows, cols = legal.nonzero(as_tuple=True)
        moves, ids = x.moves[rows, cols], x.ids[rows, cols]
        counts = legal.sum(1, keepdim=True)
        choices = m.move(torch.cat((moves, m.embedding(ids).flatten(1)), 1))
        pooled = _mean(choices, rows, counts)
        context = m.context(torch.cat((x.state[:, : m.dims[0]], pooled), 1))
        logits = m.policy(choices + context[rows]).squeeze(1)
        base = _spread(logits, legal)
        prior = (0.70 * (base - base.amax(1, keepdim=True))).clamp(min=-8)[rows, cols]
        if m.endgame is None:
            heads = [(m.refine, None)]
        else:
            late = (x.state[:, 1] * 57).round() >= m.endgame_floor
            heads = [(m.refine, ~late), (m.endgame, late)]
        picks = torch.zeros(len(legal), dtype=torch.long)
        for head, where in heads:
            if where is None or where.all():
                part = rows, moves, ids, choices, prior
                picks = _refine(head, x, part, context, legal, counts)
                break
            if where.any():
                games = where.nonzero().squeeze(1)
                own = where[rows]
                place = where.cumsum(0) - 1
                part = place[rows[own]], moves[own], ids[own], choices[own], prior[own]
                view = Choices(*(t[games] for t in x))
                picks[games] = _refine(
                    head, view, part, context[games], legal[games], counts[games]
                )
        return picks


def _common(layers, state):
    """layers(state) without the columns that are zero in every row: cards and relics nobody has."""
    first = layers[0]
    used = state.any(0).nonzero().squeeze(1)
    return layers[1:](
        F.linear(state.index_select(1, used), first.weight.index_select(1, used), first.bias)
    )


def _mean(values, rows, counts):
    total = torch.zeros(len(counts), values.size(1))
    return total.index_add_(0, rows, values) / counts


def _spread(values, legal):
    padded = torch.full(legal.shape, -1e9)
    padded[legal] = values
    return padded


def _refine(head, x, part, context, legal, counts):
    """Refinement.forward on packed moves. The value estimate is not needed."""
    rows, moves, ids, choices, prior = part
    move = head.options(torch.cat((moves, head.emb(ids).flatten(1), choices / 10), 1))
    pooled = _mean(move, rows, counts)
    state = head.actor(torch.cat((_common(head.common, x.state), context / 10, pooled), 1))
    change = head.delta(torch.cat((move, move * state[rows]), 1)).squeeze(1)
    scores = _spread(prior + change, legal)
    if head.draft is not None and x.state[:, REWARD].any():  # it only moves card rewards
        scores = head.draft(x, scores).masked_fill(~legal, -1e9)
    return scores.argmax(1)
