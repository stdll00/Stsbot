"""One-decision finishes for the Silent, including automatic poison resolution.

Prefer existing winning plays, then the engine's certified free kills. Other
finishes require sufficient visible damage and deterministic combat resolution.
"""

import numpy as np
from sts_env import layout, vocab_names
from sts_env.preview import TALLY

from .student import LAYOUT
from .tactics import CARDS, RELICS, SOURCE, VERB

TARGET = LAYOUT["tgt_row"]
POWER = ("", *vocab_names()["power"])
HITS = {
    "Dagger Spray": 2,
    "Glass Knife": 2,
    "Riddle With Holes": 5,
    "Eviscerate": 3,
    "Strike_G": 1,
    "Neutralize": 1,
    "Slice": 1,
    "Shiv": 1,
    "Dash": 1,
    "Predator": 1,
    "Die Die Die": 1,
    "Poisoned Stab": 1,
    "Bane": 1,
    "Deadly Poison": 0,
    "Crippling Poison": 0,
    "Catalyst": 0,
}
RANDOM = [
    TALLY[k]
    for k in (
        "draws_hidden",
        "draws_known",
        "shuffles_refill",
        "shuffles_full",
        "random_cards",
        "random_discards",
        "random_exhausts",
        "random_hits",
        "autoplays",
        "random_costs",
        "saved_lizard",
        "saved_fairy",
    )
]


def _damage(hit, hits, block, poison, envenom, skull):
    """Only a hit that penetrates block applies Envenom. Poison bypasses block."""
    if hit <= 0:
        return poison
    penetrations = max(0, hits - block // hit)
    added = penetrations * (envenom + skull) if envenom > 0 else 0
    return max(0, hit * hits - block) + poison + added


def _candidates(obs, legal, magic):
    """Check the public damage bound for every non-minion, ignoring incidental bonuses."""
    powers = [{} for _ in range(len(obs["monsters"]) + 1)]
    for owner, power, amount in obs["powers"][:, :3]:
        if power:
            powers[owner][POWER[power]] = int(amount)
    relics = {RELICS[k] for k in obs["relics"][:, 0] if k}
    if relics.intersection(("The Specimen", "Strange Spoon")):
        return
    skull = int("Snake Skull" in relics)
    envenom = powers[0].get("Envenom", 0)
    targets = []
    for i, monster in enumerate(obs["monsters"]):
        if not monster[0] or monster[3] <= 0 or monster[12]:
            continue
        enemy = powers[i + 1]
        if enemy.keys() & {"Invincible", "Intangible", "Curl Up", "Malleable", "Unawakened"}:
            return
        targets.append((i, int(monster[3]), int(monster[5]), enemy))
    if not targets:
        return
    for action in legal:
        if VERB[action] == "END_TURN":
            if all(enemy.get("Poison", 0) >= hp for _, hp, _, enemy in targets):
                yield int(action)
            continue
        if VERB[action] != "PLAY":
            continue
        source = SOURCE[action]
        card = obs["cards"][source]
        name = CARDS[card[0]]
        if name not in HITS:
            continue
        for i, hp, block, enemy in targets:
            poison = enemy.get("Poison", 0)
            if TARGET[action] in (-1, i):
                hits = 2 if name == "Bane" and poison else HITS[name]
                hit = int(obs["hand_dmg"][source, i])
                if enemy.get("Artifact", 0):
                    total = _damage(hit, hits, block, poison, 0, 0)
                else:
                    if name in ("Deadly Poison", "Poisoned Stab", "Crippling Poison"):
                        poison += int(card[magic]) + skull
                    elif name == "Catalyst" and poison:
                        poison *= 3 if card[4] else 2
                    total = _damage(hit, hits, block, poison, envenom, skull)
            else:
                total = poison
            if total < hp:
                break
        else:
            yield int(action)


def make_lethal(game):
    """Postprocess a single live Silent policy choice after the policy releases its pool."""
    schema, env = game.schema, game.env
    combat = schema.code("decision_kind", "COMBAT_TURN")
    s = {c.name: c.offset for c in schema["scalars"].columns}
    magic = schema.col("cards", "magic")
    won, lost = (schema.col("events", name) for name in ("combat_won", "hp_lost"))
    start = s["free_kill_plays_0"]

    def choose(obs, prior):
        state = obs["scalars"]
        if (
            state[s["decision_kind"]] != combat
            or state[s["obs_overflow"]]
            or state[s["runic_dome"]]
        ):
            return prior
        incoming = int(state[s["incoming_max"]]) - int(state[s["block"]])
        if not (
            incoming >= state[s["hp"]]
            or (VERB[prior] == "END_TURN" and incoming > 0)
            or VERB[prior] == "USE_POTION"
        ):
            return prior
        free = None
        if state[start : start + 3].any():
            certified = layout.free_kill_mask(state[start : start + 3]) & (obs["mask"] != 0)
            if certified[prior]:
                return prior
            if certified.any():
                free = int(certified.argmax())
                if VERB[prior] == "USE_POTION":
                    return free
        if env.pool_live:
            return prior
        # Even a non-certified END_TURN or a card outside HITS may already win,
        # e.g. from poison. Only save a potion or replace a non-winning move.
        actions = [prior]
        if free is None:
            actions.extend(
                a for a in _candidates(obs, np.flatnonzero(obs["mask"]), magic) if a != prior
            )
        if free is None and len(actions) == 1:
            return prior
        try:
            # A public, unrelated root. The winning transition must not have
            # drawn or rolled anything in combat. Post-win rewards are ignored.
            roots, failed = env.pool_roots([0], [0], strict=False)
            if len(failed) or env.pool_stopped(roots).any():
                return prior
            out = env.alloc_pool_block(len(actions))
            children = env.pool_expand(np.repeat(roots, len(actions)), np.asarray(actions), out)
            stable = (env.pool_tally(children)[:, RANDOM] == env.pool_tally(roots)[:, RANDOM]).all(
                1
            )
            wins = (
                stable
                & (out["events"][:, won] > 0)
                & (out["events"][:, lost] == 0)
                & (out["error_code"] == 0)
                & (out["truncated"] == 0)
            )
            if wins[0] and VERB[prior] != "USE_POTION":
                return prior
            if free is not None:
                return free
            wins[0] = False
            return actions[wins.argmax()] if wins.any() else prior
        finally:
            env.pool_clear()

    return choose
