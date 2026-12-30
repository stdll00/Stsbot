"""Preview a proposed Silent play through the current turn in public samples."""

import numpy as np
from sts_env.preview import TALLY

from .rescue import FAIRY, LIZARD
from .silent_lethal import RANDOM
from .tactics import VERB

_SAVES = [TALLY["saved_fairy"], TALLY["saved_lizard"]]


def resources(view):
    relics = view["relics"][0]
    pots = view["potions"][0, :, 1]
    return (
        int(np.count_nonzero(pots)),
        int(np.count_nonzero(pots == FAIRY)),
        int(np.count_nonzero((relics[:, 0] == LIZARD) & (relics[:, 2] == 0))),
    )


def _legal(mask, move):
    return (
        isinstance(move, (int, np.integer))
        and not isinstance(move, bool)
        and 0 <= move < len(mask)
        and mask[move]
    )


def forecast(game, proposal, follow, *, samples=3, check_block=False):
    """Return sampled outcomes, or None if any world cannot finish the turn.

    The first line illustrates one sample. Even matching action IDs across all
    samples do not guarantee identical draws or a legal continuation in play.
    """
    env, schema = game.env, game.schema
    live = game.observe()
    if (
        game.character != "silent"
        or len(live["mask"]) != 1
        or env.pool_live
        or type(samples) is not int
        or samples < 1
        or not _legal(live["mask"][0], proposal)
    ):
        return None
    s = {c.name: c.offset for c in schema["scalars"].columns}
    e = {c.name: c.offset for c in schema["events"].columns}
    state = live["scalars"][0]
    turn = int(state[s["turn"]])
    if (
        state[s["decision_kind"]] != schema.code("decision_kind", "COMBAT_TURN")
        or state[s["runic_dome"]]
        or state[s["obs_overflow"]]
    ):
        return None

    # All proposals on this turn share synthetic draws, independent of the run seed.
    seeds = 842017 + 7919 * turn + 104729 * np.arange(samples, dtype=np.uint64)
    potions = schema.col("potions", "potion_id")
    count = np.count_nonzero(live["potions"][0, :, potions])
    wins = deaths = 0
    used = lost = False
    lines, health = [], []
    blocked = check_block
    try:
        slots, failed = env.pool_roots(np.zeros(samples, dtype=np.int64), seeds, strict=False)
        if len(failed) or env.pool_stopped(slots).any():
            return None
        before = env.pool_tally(slots)
        out = env.alloc_pool_block(1)
        for i in range(samples):
            line = []
            move = int(proposal)
            state = live["scalars"][0]
            for _ in range(28):
                # At END_TURN the enemy can act and draw the next hand.
                # Check determinism *before* that draw and require visible block.
                if blocked and VERB[move] == "END_TURN":
                    tally = env.pool_tally(slots[i : i + 1])[0]
                    blocked = bool(
                        state[s["block"]] >= state[s["incoming_max"]]
                        and not (tally[RANDOM] != before[i, RANDOM]).any()
                    )
                line.append(move)
                env.pool_step(slots[i : i + 1], [move], out)
                state, events = out["scalars"][0], out["events"][0]
                if (
                    out["error_code"][0]
                    or out["truncated"][0]
                    or events[e["illegal"]]
                    or events[e["final_overflow"]]
                    or state[s["obs_overflow"]]
                ):
                    return None
                if (
                    VERB[move] in ("USE_POTION", "DISCARD_POTION")
                    or events[e["potions_used"]]
                    or np.count_nonzero(out["potions"][0, :, potions]) < count
                ):
                    used = True
                lost |= bool(events[e["hp_lost"]])
                won, died = bool(events[e["combat_won"]]), bool(events[e["death"]])
                if out["terminated"][0]:
                    if not (won or died):
                        return None
                    health.append(int(out["ep_stats"][0, schema.col("ep_stats", "hp")]))
                    break
                # Well-Laid Plans can mark turns_ended before retain selection
                # and the enemy attack. Wait for the turn counter itself.
                if won or died or state[s["turn"]] != turn:
                    health.append(int(state[s["hp"]]))
                    break
                mask = out["mask"][0]
                if not mask.any():
                    return None
                if mask.sum() == 1:
                    move = int(mask.argmax())
                else:
                    choice = follow({k: out[k][0] for k in schema.obs_tables})
                    if not _legal(mask, choice):
                        return None
                    move = int(choice)
            else:
                return None
            if blocked:
                blocked = (
                    not (won or died)
                    and VERB[line[-1]] == "END_TURN"
                    and all(VERB[a] == "PLAY" for a in line[:-1])
                )
            lines.append(line)
            wins += won
            deaths += died
        changed = env.pool_tally(slots) != before
        used |= bool(changed[:, _SAVES].any())
    finally:
        env.pool_clear()
    return {
        **({"blocked": blocked} if check_block else {}),
        "samples": samples,
        "wins": wins,
        "deaths": deaths,
        "min_hp": min(health),
        "max_hp": max(health),
        "resource_used": used,
        "hp_lost": lost,
        "stable": not changed[:, RANDOM].any(),
        "line": lines[0],
        "agreement": all(line == lines[0] for line in lines),
    }
