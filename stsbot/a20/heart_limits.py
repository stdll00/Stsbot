"""Public margins for the Heart fight, in the same units in training and live search."""

import numpy as np

from .review import V

# Prior scales in units of damage to the Heart. The untrained coefficients are zero.
SCALES = {
    "announced_lethal": 24,
    "after_hand_lethal": 24,
    "margin": 1.5,
    "after_hand_margin": 1.5,
    "wrath_lethal": 20,
    "beat_room": 6,
    "cap_covers_hp": 24,
    "possible_damage": 0.6,
    "enough_attacks": 24,
    "hp_beyond_cap": 0.3,
    "near_death": 0.6,
}
BEAT = V["power"].index("BeatOfDeath")
CAP = V["power"].index("Invincible")


def margins(obs):
    """Estimate resources from the current hand, without inferring a hidden intent.

    Card totals consider affordability one card at a time. They are features for
    ranking, not a proof of a playable sequence or of unavoidable damage.
    """
    s = obs["scalars"]
    hp, block = s[:, 4], s[:, 6]
    visible = (s[:, 17] == 0) & (s[:, 31] == 0)
    incoming = np.maximum(0, s[:, 67] - block)
    cards = obs["cards"][:, :10]
    usable = (cards[:, :, 1] == 1) & (cards[:, :, 6] >= -1) & (cards[:, :, 6] <= s[:, 7, None])
    defense = (np.maximum(0, cards[:, :, 10]) * usable).sum(1)
    damage = (np.maximum(0, cards[:, :, 8]) * usable).sum(1)
    powers = obs["powers"]

    def amount(power):
        return ((powers[:, :, 0] != 0) * (powers[:, :, 1] == power) * powers[:, :, 2]).sum(1)

    beat = amount(BEAT)
    cap = np.maximum(0, amount(CAP))
    enemy = obs["monsters"][:, 0, 3]
    need = enemy + obs["monsters"][:, 0, 5]
    possible = np.minimum(need, np.minimum(damage, cap))
    return np.column_stack(
        (
            visible & (incoming >= hp),
            visible & (incoming >= hp + defense),
            visible * np.clip(hp - incoming, -25, 25),
            visible * np.clip(hp - incoming + defense, -25, 25),
            visible & (incoming >= hp) & (s[:, 61] == 2),
            np.where(beat > 0, np.clip((hp + block - 1) / np.maximum(1, beat), 0, 8), 8),
            cap >= enemy,
            possible,
            possible >= need,
            np.maximum(0, enemy - cap),
            np.minimum(150, enemy),
        )
    )
