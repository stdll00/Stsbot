"""Character-specific decisions using only the current public observation."""

import numpy as np
from sts_env import layout, vocab_names

from .characters import SEARCH_CHARACTERS
from .student import LAYOUT

CARDS = ("", *vocab_names()["card"])
VERB = np.asarray(layout.VERBS)[LAYOUT["verb"]]
SOURCE = LAYOUT["src_row"]
RELICS = ("", *vocab_names()["relic"])
MARK_OF_THE_BLOOM = RELICS.index("Mark of the Bloom")
BOSS_SWAP = vocab_names()["neow_type"].index("BOSS_RELIC") + 1
REWARDS = ("", *vocab_names()["reward_type"])

# The rollout policy supplies examples for drafting and smithing. These are
# priors, never a constraint on what the trained model may take or skip.
PRIORITY = {
    "defect": (
        "Electrodynamics",
        "Biased Cognition",
        "Defragment",
        "Glacier",
        "Self Repair",
        "Sunder",
        "Ball Lightning",
        "Cold Snap",
        "Doom and Gloom",
        "Core Surge",
        "Seek",
        "Echo Form",
        "Chill",
        "Coolheaded",
        "Go for the Eyes",
        "Reinforced Body",
        "Sweeping Beam",
        "Streamline",
        "Compile Driver",
        "Beam Cell",
        "Hologram",
    ),
    "watcher": (
        "MentalFortress",
        "TalkToTheHand",
        "Scrawl",
        "Tantrum",
        "CutThroughFate",
        "Wallop",
        "FearNoEvil",
        "EmptyFist",
        "BowlingBash",
        "CarveReality",
        "Vault",
        "FlurryOfBlows",
        "InnerPeace",
        "EmptyBody",
        "Consecrate",
        "Calm",
        "Crescendo",
        "FollowUp",
        "Protect",
        "SashWhip",
        "CrushJoints",
    ),
    "silent": (
        "Glass Knife",
        "Corpse Explosion",
        "Adrenaline",
        "Wraith Form v2",
        "Footwork",
        "Terror",
        "Blade Dance",
        "Dagger Spray",
        "Dash",
        "Backstab",
        "Leg Sweep",
        "Die Die Die",
        "Bouncing Flask",
        "Noxious Fumes",
        "PiercingWail",
        "Predator",
        "Dagger Throw",
        "All Out Attack",
        "Poisoned Stab",
        "Backflip",
        "Acrobatics",
    ),
}
UPGRADE = {"defect": "Zap", "silent": "Neutralize", "watcher": "Eruption"}


def boss_swap(obs, i, fallback):
    """Trade the starter relic only when Neow actually offers a swap."""
    for action in np.flatnonzero(obs["mask"][i]):
        if VERB[action] == "CHOOSE_OPTION" and obs["options"][i, SOURCE[action], 1] == BOSS_SWAP:
            return action
    return fallback


class Tactics:
    def __init__(self, schema, character, expedition=False, route=None):
        self.ascent = False
        self.route = route
        self.expedition = expedition
        self.schema = schema
        self.character = character
        self.s = {c.name: c.offset for c in schema["scalars"].columns}
        self.card_reward = vocab_names()["reward_type"].index("CARD") + 1
        self.reward = schema.code("option_kind", "REWARD")
        self.camp = ("", *vocab_names()["campfire_option"])

    def apply(self, obs, actions, logits, choices, active, teaching=False):
        """Open the offer before judging it. Save potions in safe ordinary rooms."""
        if self.character not in SEARCH_CHARACTERS:
            return
        s = self.s
        for i in np.flatnonzero(active):
            state = obs["scalars"][i]
            kind = self.schema.enums["decision_kind"][state[s["decision_kind"]]]
            verb = VERB[actions[i]]
            if self.expedition and kind in (
                "NEOW",
                "COMBAT_REWARD",
                "BOSS_RELIC",
                "SHOP",
                "CAMPFIRE",
                "DECK_SELECT",
                "CARD_REWARD",
                "MAP",
            ):
                if kind != "NEOW":
                    actions[i] = self._route(obs, i, kind, state, actions[i])
                if self.ascent and kind == "NEOW":
                    actions[i] = boss_swap(obs, i, actions[i])
                elif self.route is not None:
                    actions[i] = self.route(self, obs, i, kind, state, actions[i])
            elif kind == "COMBAT_REWARD" and verb == "CONFIRM":
                for a in np.flatnonzero(obs["mask"][i]):
                    if VERB[a] != "CHOOSE_OPTION":
                        continue
                    item = obs["options"][i, SOURCE[a]]
                    if item[0] == self.reward and item[1] == self.card_reward:
                        actions[i] = a
                        break
            elif (
                kind == "COMBAT_TURN"
                and verb == "USE_POTION"
                and self.character in ("silent", "watcher")
                and state[s["room_kind"]] == self.schema.code("room_symbol", "MONSTER")
                and state[s["hp"]] + state[s["block"]] > state[s["incoming_max"]]
            ):
                for col in logits[i].argsort(descending=True):
                    a = int(choices.actions[i, col])
                    if a >= 0 and VERB[a] in ("PLAY", "END_TURN"):
                        actions[i] = a
                        break
            elif teaching and kind in ("CARD_REWARD", "DECK_SELECT", "CAMPFIRE", "MAP"):
                actions[i] = self._example(obs, i, kind, state, actions[i])

    def _example(self, obs, i, kind, state, fallback):
        s = self.s
        legal = np.flatnonzero(obs["mask"][i])
        health = state[s["hp"]] / max(1, state[s["max_hp"]])
        if kind == "CAMPFIRE":
            want = "RestOption" if health < 0.61 else "SmithOption"
            if state[s["act"]] == 3 and state[s["floor"]] >= 47 and not state[s["ruby_key"]]:
                want = "RecallOption"
            for a in legal:
                if (
                    VERB[a] == "CHOOSE_OPTION"
                    and self.camp[obs["options"][i, SOURCE[a], 1]] == want
                ):
                    return a
        elif kind == "MAP":

            def path_score(a):
                route = obs["paths"][i, SOURCE[a] + 1]

                def path(k):
                    return int(route[self.schema.col("paths", k)])

                # Prefer flexible paths with a rest before a forced elite.
                return (
                    2 * path("end_rest_max")
                    - 2 * path("rest_elite_min")
                    - path("end_elite_min")
                    + path("end_monster_max") * 0.2
                    + (3 if health < 0.5 and path("next_rest_min") == 1 else 0)
                )

            options = [a for a in legal if VERB[a] == "CHOOSE_OPTION"]
            if options:
                return max(options, key=path_score)
        else:
            offers = {
                CARDS[obs["cards"][i, SOURCE[a], 0]]: a for a in legal if VERB[a] == "SELECT_CARD"
            }
            order = PRIORITY[self.character]
            if kind == "DECK_SELECT":
                if state[s["select_purpose"]] != self.schema.code("select_purpose", "UPGRADE"):
                    return fallback
                order = (UPGRADE[self.character], *order)
            for name in order:
                if name in offers:
                    return offers[name]
            if kind == "CARD_REWARD":
                # Take an early damage source even if the draft prior doesn't know it.
                if state[s["floor"]] < 9 and offers:
                    damage = self.schema.col("cards", "base_damage")
                    best = max(offers.values(), key=lambda a: obs["cards"][i, SOURCE[a], damage])
                    if obs["cards"][i, SOURCE[best], damage] >= 7:
                        return best
                return next((a for a in legal if VERB[a] == "SKIP"), fallback)
        return fallback

    def _route(self, obs, i, kind, state, fallback):
        """Collect rewards, spend at shops and route around forced fights in Act 2."""
        s = self.s
        act = state[s["act"]]
        legal = np.flatnonzero(obs["mask"][i])
        options = [a for a in legal if VERB[a] == "CHOOSE_OPTION"]

        def option(a):
            return obs["options"][i, SOURCE[a]]

        def preferred(offers, names, default=fallback):
            return next((offers[k] for k in names if k in offers), default)

        if kind == "COMBAT_REWARD":
            rewards = {REWARDS[option(a)[1]]: a for a in options if option(a)[0] == self.reward}
            # The blue key replaces the linked relic. Leave it for the last Act.
            order = ["EMERALD_KEY", "STOLEN_GOLD", "GOLD", "RELIC", "CARD"]
            if act >= 3 and not state[s["sapphire_key"]]:
                order.insert(0, "SAPPHIRE_KEY")
            return preferred(rewards, order)
        if kind == "BOSS_RELIC":
            offers = {RELICS[option(a)[1]]: a for a in options}
            return preferred(
                offers,
                (
                    "Pandora's Box",
                    "Fusion Hammer",
                    "Cursed Key",
                    "Nuclear Battery",
                    "VioletLotus",
                    "SlaversCollar",
                    "Sozu",
                    "Astrolabe",
                    "Calling Bell",
                    "HolyWater",
                    "Inserter",
                    "Runic Pyramid",
                    "Ectoplasm",
                    "Black Star",
                    "Empty Cage",
                    "Tiny House",
                ),
            )
        if kind == "MAP":
            if act < 2 or not options:
                return fallback

            def score(a):
                route = obs["paths"][i, SOURCE[a] + 1]

                def path(k):
                    return int(route[self.schema.col("paths", k)])

                room = self.schema.enums["room_symbol"][path("symbol")]
                priority = {
                    "REST": 3,
                    "EVENT": 2,
                    "SHOP": 1 if state[s["gold"]] >= 75 else -0.3,
                    "ELITE": -2,
                    "EMERALD": -2,
                }.get(room, 0)
                if act == 3 and not state[s["emerald_key"]]:
                    priority += 10 * (path("green_key") == 1) + 12 * (room == "EMERALD")
                return (
                    priority
                    + path("end_rest_max")
                    - 0.8 * path("end_elite_min")
                    - 0.5 * path("end_monster_min")
                )

            return max(options, key=score)
        cards = {CARDS[obs["cards"][i, SOURCE[a], 0]]: a for a in legal if VERB[a] == "SELECT_CARD"}
        if kind == "SHOP":
            relic = self.schema.code("option_kind", "SHOP_RELIC")
            purge = self.schema.code("option_kind", "SHOP_PURGE")
            offers = {RELICS[option(a)[1]]: a for a in options if option(a)[0] == relic}
            leave = next((a for a in legal if VERB[a] == "SKIP"), fallback)
            remove = next((a for a in options if option(a)[0] == purge), leave)
            purchase = preferred(
                offers,
                (
                    "Incense Burner",
                    "PreservedInsect",
                    "Membership Card",
                    "Vajra",
                    "Oddly Smooth Stone",
                    "Toxic Egg 2",
                    "Orichalcum",
                    "DataDisk",
                    "Kunai",
                    "Shuriken",
                    "Pantograph",
                ),
                remove,
            )
            return preferred(cards, PRIORITY[self.character][:12], purchase)
        if kind == "DECK_SELECT" and state[s["select_purpose"]] == self.schema.code(
            "select_purpose", "REMOVE"
        ):
            return preferred(
                cards,
                (
                    "Regret",
                    "Pain",
                    "Doubt",
                    "Normality",
                    "Clumsy",
                    "Injury",
                    "Decay",
                    "Shame",
                    "Parasite",
                    "Strike_B",
                    "Strike_G",
                    "Defend_P",
                ),
            )
        return self._example(obs, i, kind, state, fallback)
