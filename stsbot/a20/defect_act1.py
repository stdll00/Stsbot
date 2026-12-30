"""Opt-in Defect strategy for surviving the Exordium with the keyed student."""

import json
from pathlib import Path

import numpy as np
from sts_env import layout, vocab_names

from .defect import DefectSearch, route
from .defect_boss import BossDraft, FirstBossSearch
from .defect_city import offers
from .defect_deck import DeckBuilder
from .defect_rollout import BossRollout
from .defect_route import CAMP, KeyRoute
from .tactics import RELICS, SOURCE, VERB, Tactics
from .turn import POTIONS, SETUP, SUSTAINED

CREDIT = Path(__file__).resolve().parents[2] / "models/a20/defect/act1.json"
MONSTERS = ("", *vocab_names()["monster"])
PLAY = VERB == "PLAY"


def confirmed_wins(games, active):
    """Shortest certified openings, up to two deterministic plays and a free kill.

    The engine settles each hit, block, orb and retaliation. Never treat a
    combat_won event on one sampled future as a proof. Recheck after each play.
    """
    env, schema = games.env, games.schema
    obs = games.observe()
    state = obs["scalars"]
    start = schema.col("scalars", "free_kill_plays_0")
    turn = schema.col("scalars", "turn")
    kind = schema.col("scalars", "decision_kind")
    combat = schema.code("decision_kind", "COMBAT_TURN")
    eligible = active & (state[:, kind] == combat)
    wins = layout.free_kill_mask(state[:, start : start + 3]) & obs["mask"].astype(bool)
    wins[~eligible] = False
    # Limit work on long fights. These cutoffs may miss a win, never certify one.
    hp = obs["monsters"][:, :, schema.col("monsters", "hp")].sum(1)
    slots = np.flatnonzero(
        eligible & ~wins.any(1) & (hp <= 65) & ((obs["mask"] & PLAY).sum(1) >= 2)
    )
    if not len(slots):
        return wins
    try:
        roots, failed = env.pool_roots(slots, np.zeros(len(slots), np.uint64), strict=False)
        valid = ~env.pool_stopped(roots)
        valid[failed] = False
        parents, owners = roots[valid], slots[valid]
        masks = obs["mask"][owners]
        opening = None
        for depth in range(2):
            rows, actions = np.nonzero(masks & PLAY)
            if not len(rows):
                break
            # Bound the second expansion even for very large hands and multiple targets.
            if depth:
                _, first, counts = np.unique(owners[rows], return_index=True, return_counts=True)
                keep = np.arange(len(rows)) - np.repeat(first, counts) < 48
                rows, actions = rows[keep], actions[keep]
            owners = owners[rows]
            opening = actions if depth == 0 else opening[rows]
            out = env.alloc_pool_block(len(rows))
            children = env.pool_expand(parents[rows], actions, out)
            if out["error_code"].any():
                raise RuntimeError("Engine error during lethal search")
            changed = env.pool_world_sig(parents[rows], detail=True) != env.pool_world_sig(
                children, detail=True
            )
            changed[:, env.world_sig_fields.index("mark_combat")] = False
            env.pool_release(parents)
            safe = np.flatnonzero(
                ~changed.any(1)
                & (out["scalars"][:, turn] == state[owners, turn])
                & (out["scalars"][:, kind] == combat)
                & (out["events"][:, schema.col("events", "hp_lost")] == 0)
                & (out["events"][:, schema.col("events", "combat_won")] == 0)
                & (out["terminated"] == 0)
                & (out["truncated"] == 0)
            )
            if not len(safe):
                break
            masks = out["mask"][safe]
            probe = env.pool_free_kill(children[safe], masks.argmax(1), audit=True)
            found = safe[(layout.free_kill_mask(probe[:, :3]) & masks.astype(bool)).any(1)]
            wins[owners[found], opening[found]] = True
            keep = safe[~wins.any(1)[owners[safe]]]
            parents, owners, opening = children[keep], owners[keep], opening[keep]
            masks = out["mask"][keep]
    finally:
        env.pool_clear()
    return wins


class BossSearch(DefectSearch):
    """Value persistent effects differently in the City and Beyond boss fights."""

    def __init__(self, games):
        super().__init__(games)
        self.ascent = self.adaptive = True
        self.width, self.depth = 6, 9

    def threatened(self, active, actions):
        """Only intervene if the student's next action ends in death in a resample."""
        env = self.games.env
        slots = np.flatnonzero(active)
        danger = np.zeros_like(active)
        if not len(slots):
            return danger
        try:
            roots, failed = env.pool_roots(slots, np.zeros(len(slots), np.uint64), strict=False)
            valid = ~env.pool_stopped(roots)
            valid[failed] = False
            slots = slots[valid]
            if len(slots):
                out = env.alloc_pool_block(len(slots))
                env.pool_expand(roots[valid], actions[slots], out)
                if out["error_code"].any():
                    raise RuntimeError("Engine error during boss survival check")
                danger[slots] = (out["terminated"] > 0) & (out["events"][:, self.e["death"]] > 0)
        finally:
            env.pool_clear()
        return danger

    def _potential(self, out):
        value = super()._potential(out)
        monsters = out["monsters"]
        ids, hp = monsters[:, :, 0], monsters[:, :, self.hp_col]

        def health(name):
            return ((ids == MONSTERS.index(name)) * hp).sum(1)

        # Collector's Torch Heads attack repeatedly. Against Automaton keep
        # Buffer for Hyper Beam. Race the Champ once he is below half health.
        value -= 0.45 * health("TorchHead")
        p = out["powers"]
        buffer = ((p[:, :, 0] == 0) & (p[:, :, 1] == self.powers["Buffer"])).astype(int)
        value += 16 * (health("BronzeAutomaton") > 0) * (buffer * p[:, :, 2]).sum(1)
        champ = ids == MONSTERS.index("Champ")
        maximum = monsters[:, :, self.games.schema.col("monsters", "max_hp")]
        value -= 0.45 * np.minimum(health("Champ"), (maximum * champ).sum(1) / 2)
        # Remove Donu's team Strength engine first. Avoid feeding Curiosity
        # on Awakened One or triggering Time Warp with little damage dealt.
        value -= 0.7 * health("Donu")
        strength = (p[:, :, 0] > 0) & (p[:, :, 1] == self.powers["Strength"])
        extra = (health("AwakenedOne") > 0) | (health("TimeEater") > 0)
        value -= 5 * extra * (strength * p[:, :, 2]).sum(1)
        return value


def reward(obs, i, prior, credit):
    """Prefer a supported paired gain over the actor's pick, including skip."""
    options = offers(obs, i)
    if prior not in options or "SKIP" not in options.values():
        return prior

    def value(a):
        return credit.get(options[a], 0.0)

    best = max(options, key=value)
    return best if value(best) > value(prior) + 0.04 else prior


class SplitSearch(DefectSearch):
    """Try to interrupt Slam before committing energy to block."""

    def __init__(self, games):
        super().__init__(games)
        self.width, self.hp_cost_scale, self.adaptive = 8, 0.8, True
        self.block = games.schema.col("cards", "block")

    def needed(self, obs, slime, actions):
        state = obs["scalars"]
        slam = slime & (state[:, self.s["incoming_max"]] >= 25)
        slam &= obs["monsters"][:, 0, 0] == MONSTERS.index("SlimeBoss")
        block = np.flatnonzero(slam & PLAY[actions])
        search = slam & (VERB[actions] == "END_TURN")
        search[block] = obs["cards"][block, SOURCE[actions[block]], self.block] > 0
        return search

    def _potential(self, out):
        health = out["monsters"][:, :, self.hp_col].sum(1)
        return 0.25 * super()._potential(out) - 5 * health


BOSS_POTIONS = SETUP | SUSTAINED
ORB_POTIONS = BOSS_POTIONS | {"FocusPotion", "Dexterity Potion", "PotionOfCapacity", "Regen Potion"}
UPGRADES = (
    "Defragment",
    "Buffer",
    "Static Discharge",
    "Loop",
    "Seek",
    "Zap",
    "Sunder",
    "Doom and Gloom",
    "Biased Cognition",
    "Dualcast",
    "Coolheaded",
    "Go for the Eyes",
    "Beam Cell",
    "Streamline",
    "Glacier",
)


def campfire(obs, i, prior):
    choices = {
        CAMP[obs["options"][i, SOURCE[a], 1]]: a
        for a in np.flatnonzero(obs["mask"][i])
        if VERB[a] == "CHOOSE_OPTION"
    }
    if choices.get("RestOption") == prior:
        return choices.get("SmithOption", prior)
    return prior


def upgrade(obs, i, prior):
    if VERB[prior] != "SELECT_CARD":
        return prior
    cards = {name: a for a, name in offers(obs, i).items()}
    return next((cards[c] for c in UPGRADES if c in cards), prior)


def boss_relic(obs, i, prior, gain):
    """Keep skips, potion use and near-ties with the student."""
    if VERB[prior] != "CHOOSE_OPTION":
        return prior
    scores = {
        a: gain.get(RELICS[obs["options"][i, SOURCE[a], 1]], 0.0)
        for a in np.flatnonzero(obs["mask"][i])
        if VERB[a] == "CHOOSE_OPTION"
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > scores[prior] + 0.025 else prior


class DefectAct1:
    def __init__(self, games, student=None):
        if games.character != "defect":
            raise ValueError("defect-act1 requires Defect")
        self.games = games
        self.boss = BossSearch(games)
        self.search_boss = True
        self.previous = False
        self.expedition = True
        self.split = None
        self.rules = Tactics(games.schema, games.character)
        # No held-out kill gain yet. Keep Act 4 search opt-in.
        self.endgame = False
        self.heart_search = False
        self.fight_search = False
        # More Act 3 boss entries did not yield more Heart attempts.
        self.elite_search = False
        self.key_route = KeyRoute(self.rules)
        self.rollout = BossRollout(games, student) if student is not None else None
        # Optional comparison only. The held-out cohort did not improve.
        self.relic_gain = {}
        self.builder = DeckBuilder(games.schema)
        self.rare_gain = json.loads(CREDIT.with_name("act1-rare.json").read_text(encoding="utf8"))[
            "gain"
        ]
        self.draft = BossDraft(games.schema)
        self.first = FirstBossSearch(games)
        self.credit = json.loads(CREDIT.read_text(encoding="utf8"))["gain"]

    def use_pre_heart_policy(self):
        """Freeze the policy at 66023fb for paired A20H data collection and evaluation."""
        self.endgame = False
        self.heart_search = False
        self.elite_search = False
        self.fight_search = False
        if self.builder:
            self.builder.heart_draft = False
            self.builder.heart_relics = False
        if self.key_route:
            self.key_route.keep_healing = False

    def use_endgame_policy(self):
        """Enable the experimental A20 Shield and Spear and Heart searches."""
        self.use_pre_heart_policy()
        self.endgame = True
        self.heart_search = True

    def use_spire_policy(self):
        """Measure the change at Shield and Spear in isolation."""
        self.use_endgame_policy()
        self.heart_search = False

    def use_city_policy(self):
        """Keep the City reward and shop improvements with the previous boss policy."""
        self.use_pre_heart_policy()
        if self.rollout:
            self.rollout.summit = False

    def use_beyond_policy(self):
        """Restore the original Act 3 policy for comparison and training."""
        self.use_city_policy()
        if self.builder:
            self.builder.city_draft = False
            self.builder.shop_ascension = None

    def use_deck_policy(self):
        """Keep the PR 5 deck choices without the new routes or lookahead."""
        self.use_beyond_policy()
        self.key_route = None
        self.rollout = None
        if self.builder:
            self.builder.beyond_support = False

    def use_merged_policy(self):
        """Freeze deck choices at PR 3 for paired comparisons and training."""
        self.use_deck_policy()
        self.builder = None
        self.rare_gain = {}

    def prepare(self, obs, active, actions):
        state, s = obs["scalars"], self.boss.s
        schema = self.games.schema
        kind = state[:, s["decision_kind"]]
        act = state[:, s["act"]]
        relic = active & (act == 1) & (kind == schema.code("decision_kind", "BOSS_RELIC"))
        for i in np.flatnonzero(relic & (state[:, s["ascension"]] == 20)):
            actions[i] = boss_relic(obs, i, actions[i], self.relic_gain)
        for i in np.flatnonzero(
            active & (act == 2) & (kind == schema.code("decision_kind", "MAP"))
        ):
            actions[i] = route(self.rules, obs, i, "MAP", state[i], actions[i])
        healthy = state[:, s["max_hp"]] - state[:, s["hp"]] <= 14
        camp = active & (act <= 2) & (kind == schema.code("decision_kind", "CAMPFIRE"))
        for i in np.flatnonzero(camp & healthy):
            actions[i] = campfire(obs, i, actions[i])
        last_smith = 3 if self.key_route else 2
        select = (
            active & (act <= last_smith) & (kind == schema.code("decision_kind", "DECK_SELECT"))
        )
        smith = state[:, s["select_purpose"]] == schema.code("select_purpose", "UPGRADE")
        for i in np.flatnonzero(select & smith):
            actions[i] = upgrade(obs, i, actions[i])

    def apply(self, obs, active, certain, actions):
        state, s = obs["scalars"], self.boss.s
        kind = state[:, s["decision_kind"]]
        act = state[:, s["act"]]
        floor = state[:, s["floor"]]
        fight = active & (kind == self.boss.combat) & (act <= 3)
        schema = self.games.schema
        early = active & (act == 1) & (floor < 16)
        for i in np.flatnonzero(early & (kind == schema.code("decision_kind", "CARD_REWARD"))):
            credit = self.credit
            if not self.previous and credit:
                credit = self.draft.scores(obs, i)
            actions[i] = reward(obs, i, actions[i], credit)
        # Keep the actor's elite routes (and their relics) when healthy.
        # Use the safer path only if another elite could end a weakened run.
        fragile = state[:, s["hp"]] * 2 < state[:, s["max_hp"]]
        avoid = early if self.previous else early & fragile
        expedition = self.expedition and not self.previous
        if expedition:
            self.prepare(obs, active, actions)
            # Only the post-boss offer was trained against skipping through Act 2.
            rare = active & (act == 1) & (floor == 16)
            if self.rare_gain:
                for i in np.flatnonzero(
                    rare & (kind == schema.code("decision_kind", "CARD_REWARD"))
                ):
                    actions[i] = reward(obs, i, actions[i], self.rare_gain)
            if self.builder:
                self.builder.apply(obs, active, actions)
        for i in np.flatnonzero(avoid & (kind == schema.code("decision_kind", "MAP"))):
            paths = obs["paths"][i]
            options = [a for a in np.flatnonzero(obs["mask"][i]) if VERB[a] == "CHOOSE_OPTION"]
            if actions[i] not in options:
                continue

            def risk(a, paths=paths):
                path = paths[SOURCE[a] + 1]
                room = schema.enums["room_symbol"][path[schema.col("paths", "symbol")]]
                return (
                    3 * int(path[schema.col("paths", "end_elite_min")])
                    + 3 * (room in ("ELITE", "EMERALD"))
                    - int(path[schema.col("paths", "end_rest_max")])
                )

            best = min(options, key=risk)
            if risk(actions[i]) >= risk(best) + 3:
                actions[i] = best
        if expedition and self.key_route:
            self.key_route.apply(obs, active, actions)
        boss = fight & ~certain & (state[:, s["room_kind"]] == self.boss.boss)
        if not self.previous:
            danger = boss & (act == 1) & self.first.danger(state)
            # Before and after a slime split, avoid replacing a good burst
            # with block unless the proposed action actually loses a sample.
            slime = boss & (act == 1) & (state[:, s["act_boss_id"]] == self.first.slime)
            if slime.any():
                danger |= self.boss.threatened(slime, actions)
            if danger.any():
                plans = self.first.plan(danger)
                actions[plans >= 0] = plans[plans >= 0]
            if self.split and slime.any():
                burst = self.split.needed(obs, slime, actions)
                if burst.any():
                    plans = self.split.plan(burst)
                    actions[plans >= 0] = plans[plans >= 0]
        # Leave setup turns to the student. Frost, Buffer and passive
        # damage may make an apparently lethal pass safe.
        later = boss & (act >= 2)
        if self.search_boss and later.any():
            plans = self.boss.plan(self.boss.threatened(later, actions))
            actions[plans >= 0] = plans[plans >= 0]
        if expedition:
            self.boss.opening_potions(obs, fight & ~certain & ~boss, actions)
        for i in np.flatnonzero(boss & (state[:, s["turn"]] == 1)):
            allowed = ORB_POTIONS if expedition and act[i] <= 2 else BOSS_POTIONS
            for a in np.flatnonzero(obs["mask"][i]):
                if (
                    VERB[a] == "USE_POTION"
                    and POTIONS[obs["potions"][i, SOURCE[a], self.boss.potion_col]] in allowed
                ):
                    actions[i] = a
                    break
        if self.search_boss and expedition and self.rollout:
            if self.fight_search:
                encounters = (
                    fight & ~boss & ~certain & (act >= 2) & (state[:, s["ascension"]] == 20)
                )
                self.rollout.encounters(obs, encounters, actions)
            if later.any():
                self.rollout.apply(obs, later, actions)
            if self.endgame:
                # Act 3 setup turns do better with the student. Try to rescue lethal
                # incoming attacks, but plan from turn one against Shield and Spear.
                danger = state[:, s["incoming_max"]] >= state[:, s["hp"]] + state[:, s["block"]]
                elite = state[:, s["room_kind"]] == self.boss.elite
                beyond = self.elite_search & (act == 3) & elite & danger
                spire = (act == 4) & elite & (floor == 55)
                heart = self.heart_search & (act == 4) & (floor == 56)
                search = (
                    active
                    & ~certain
                    & (kind == self.boss.combat)
                    & (state[:, s["ascension"]] == 20)
                    & (beyond | spire | heart)
                )
                if search.any():
                    self.rollout.endgame(obs, search, actions)
