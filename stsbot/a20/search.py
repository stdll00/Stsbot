"""Short combat search with the engine's hidden-information checks."""

import numpy as np
import torch
from sts_env import layout

from .student import LAYOUT


def two_card_wins(games, choices, active):
    """Identify legal attacks that leave a confirmed free kill in the same turn."""
    env = games.env
    obs = games.observe()
    result = np.zeros(choices.actions.shape, dtype=bool)
    actions = choices.actions.numpy()
    search = active & ~choices.free_kills.any(1).numpy()
    rows, cols = np.nonzero(
        search[:, None]
        & (actions >= layout.PLAY_BASE)
        & (actions < layout.USE_POTION_BASE)
        & (LAYOUT["tgt_row"][actions] >= 0)
    )
    if not len(rows):
        return torch.from_numpy(result)

    # Resample the unknowns, never expand the real RNG state or draw order.
    slots, owners = np.unique(rows, return_inverse=True)
    roots, failed = env.pool_roots(slots, np.zeros(len(slots), dtype=np.uint64), strict=False)
    try:
        valid = ~np.isin(owners, failed)
        parents = roots[owners[valid]]
        rows, cols = rows[valid], cols[valid]
        if not len(parents):
            return torch.from_numpy(result)
        out = env.alloc_pool_block(len(parents))
        children = env.pool_expand(parents, actions[rows, cols], out)
        if out["error_code"].any():
            raise RuntimeError("Engine error during combat lookahead")
        turn = games.schema.col("scalars", "turn")
        # world.rs marks every combat step, including a plain Strike. Require
        # every other field (draw pile, RNG streams, hidden reads) to stay fixed.
        changed = env.pool_world_sig(parents, detail=True) != env.pool_world_sig(
            children, detail=True
        )
        changed[:, env.world_sig_fields.index("mark_combat")] = False
        keep = (
            ~changed.any(1)
            & (out["scalars"][:, turn] == obs["scalars"][rows, turn])
            & (out["events"][:, games.schema.col("events", "hp_lost")] == 0)
            & (out["events"][:, games.schema.col("events", "combat_won")] == 0)
            & (out["terminated"] == 0)
            & (out["truncated"] == 0)
        )
        if keep.any():
            # Search clones can omit the free-kill features. Ask the engine explicitly.
            next_actions = out["mask"][keep].argmax(1)
            probe = env.pool_free_kill(children[keep], next_actions, audit=True)
            result[rows[keep], cols[keep]] = (
                layout.free_kill_mask(probe[:, :3]) & (out["mask"][keep] != 0)
            ).any(1)
    finally:
        env.pool_clear()
    return torch.from_numpy(result)
