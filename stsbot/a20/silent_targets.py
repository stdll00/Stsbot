"""Keep the chosen card but focus damage on the Collector's or Automaton's helpers."""

import numpy as np

from .silent_finisher import MONSTER, TimeWarp
from .silent_lethal import HITS, POWER, TARGET
from .tactics import CARDS, SOURCE, VERB

COLLECTOR = MONSTER.index("TheCollector")
AUTOMATON = MONSTER.index("BronzeAutomaton")
HELPERS = {COLLECTOR: MONSTER.index("TorchHead"), AUTOMATON: MONSTER.index("BronzeOrb")}
# The original choice of target matters for reducing the immediate threat
# and amplifying damage already invested in an enemy.
PRESERVE = frozenset(
    ("Neutralize", "Leg Sweep", "Malaise", "Sucker Punch", "Dark Shackles", "Catalyst", "Terror")
)


class SilentBossTargets(TimeWarp):
    """Use public intents to choose among legal targets, keeping the Act III rule."""

    def __init__(self, schema, *, ascension=0):
        super().__init__(schema, ascension=ascension)
        self.damage = schema.col("monsters", "intent_dmg")

    def choose(self, obs, prior):
        state, s = obs["scalars"], self.s
        if state[s["floor"]] != 33:
            return super().choose(obs, prior)
        free = s["free_kill_plays_0"]
        if (
            state[s["decision_kind"]] != self.combat
            or state[s["ascension"]] != self.ascension
            or state[s["runic_dome"]]
            or state[s["obs_overflow"]]
            or state[free : free + 3].any()
            or VERB[prior] != "PLAY"
            or TARGET[prior] < 0
        ):
            return prior
        source = SOURCE[prior]
        card = CARDS[obs["cards"][source, 0]]
        if card in PRESERVE:
            return prior
        foes = obs["monsters"]
        legal = {
            int(TARGET[m]): int(m)
            for m in np.flatnonzero(obs["mask"])
            if VERB[m] == "PLAY"
            and SOURCE[m] == source
            and TARGET[m] >= 0
            and foes[TARGET[m], self.hp] > 0
        }
        boss = next((j for j in legal if foes[j, 0] in HELPERS), None)
        if boss is None:
            return prior
        enemy = foes[boss, 0]
        effects = {
            (owner - 1, POWER[p]): int(n) for owner, p, n in obs["powers"][:, :3] if owner and p
        }

        def remaining(j):
            return int(foes[j, self.hp]) - effects.get((j, "Poison"), 0)

        def cost(j):
            return remaining(j) + int(foes[j, self.armor])

        # Stay on the current line when the boss is close to dying. This
        # is a conservative margin for switching targets, not a lethal test.
        damage = max(0, int(obs["hand_dmg"][source, boss])) * HITS.get(card, 1)
        if remaining(boss) <= 0 or cost(boss) <= max(35, damage + 12):
            return prior
        helpers = [j for j in legal if foes[j, 0] == HELPERS[enemy] and remaining(j) > 0]
        if enemy == COLLECTOR:
            if len(helpers) < 2:
                return prior
        elif not any(effects.get((j, "Stasis")) for j in helpers):
            return prior

        def priority(j):
            # Discount targets that can damage all enemies or return a stolen card.
            effective = cost(j) - 12 * bool(effects.get((j, "CorpseExplosionPower")))
            if enemy == AUTOMATON and effects.get((j, "Stasis")):
                effective -= 10
            attack = int(foes[j, self.damage]) * max(1, int(foes[j, self.hits]))
            return effective, -attack, legal[j] != prior

        return legal[min(helpers, key=priority)]
