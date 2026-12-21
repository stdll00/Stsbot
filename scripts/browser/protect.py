"""Apply public key constraints and immediate survival checks to Ironclad's ranking."""

import numpy as np

if "KeyGuard" not in globals():
    from stsbot.a20.keys import KeyGuard
    from stsbot.a20.tactics import VERB


def make_protection(schema, advance):
    guard = KeyGuard(schema)
    s = guard.s
    combat = guard.choices["COMBAT_TURN"]
    won = schema.col("events", "combat_won")
    width = len(schema["events"].columns)
    playable = np.isin(VERB, ("PLAY", "USE_POTION", "END_TURN"))
    seeds = [7919, 104729, 15485863]

    def protect(obs):
        state = obs["scalars"]
        legal = np.flatnonzero(obs["mask"])
        if len(legal) <= 1:
            return None
        # Do not filter the UI's legal moves. The caller re-encodes the allowed
        # subset for a second ranking only when the first choice is blocked.
        allowed = obs["mask"]
        reasons = {}
        if state[s["act"]] == 3:
            for move in legal:
                change = guard.restrict(obs, move)
                if change:
                    reasons[int(move)], allowed = change
        if (
            state[s["decision_kind"]] == combat
            and not state[s["runic_dome"]]
            and (
                state[s["incoming_max"]] >= state[s["hp"]] + state[s["block"]]
                or state[s["hp"]] <= (10 if state[s["floor"]] == 56 else 5)
                or state[s["cards_played_this_turn"]] >= 15
                or state[s["turn"]] >= 27
            )
        ):
            actions = np.flatnonzero(allowed & playable)
            if len(actions) > 1:
                moves = np.repeat(actions, len(seeds))
                n = len(moves)
                request = np.column_stack(
                    (np.arange(n), moves, np.tile(seeds, len(actions)))
                ).astype(np.int32)
                raw = advance(request)
                if raw is not None:
                    # The last two tables in the simulator packet are events and terminated.
                    events = np.frombuffer(raw, "<i4", n * width, len(raw) - n * (4 * width + 1))
                    ended = np.frombuffer(raw, "u1", n, len(raw) - n)
                    lost = ((ended != 0) & (events[won::width] == 0)).reshape(-1, len(seeds))
                    safe = actions[~lost.any(1)]
                    fatal = actions[lost.all(1)]
                    if len(safe) and len(fatal):
                        allowed = np.zeros_like(allowed)
                        allowed[safe] = 1
                        reasons.update({int(a): "lethal" for a in fatal})
        return (reasons, allowed) if reasons else None

    return protect
