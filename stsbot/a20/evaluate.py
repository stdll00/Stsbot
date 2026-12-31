"""Score the first full A20H run of each slot, including losses from the engine caps."""

import csv
from collections import Counter

import numpy as np
import torch
from sts_env import eval_seed

from .characters import DEFAULT
from .environment import CONFIG, Runs
from .keys import KeyGuard
from .search import two_card_wins
from .specialist import build as specialist
from .student import Student
from .tactics import Tactics
from .turn import TurnSearch


def choose(logits, choices, assist, openers=None):
    picks = logits.argmax(1)
    if not assist:
        return picks, torch.zeros_like(picks, dtype=torch.bool)
    # The engine verifies immediate combat wins with no persistent resource cost.
    free = choices.free_kills
    if openers is not None:
        free = torch.where(free.any(1, keepdim=True), free, openers)
    best = logits.masked_fill(~free, -torch.inf).argmax(1)
    adjusted = torch.where(free.any(1), best, picks)
    return adjusted, adjusted != picks


class SmallPolicy:
    """Use the same decision procedure for batch evaluation and single-run recording."""

    def __init__(self, games, model, strategy):
        self.games = games
        self.model = model
        self.encode = model.encoder(games.schema)
        self.assist = strategy not in ("none", "keys")
        self.keys = KeyGuard(games.schema) if strategy == "keys" else None
        self.endgame = None
        self.defect = None
        self.deep = None
        if strategy == "deep":
            from .deep import DeepBattles

            self.deep = DeepBattles(games, model)
            if games.character != "defect":
                # The student decides everything outside of fights.
                self.assist = False
                self.keys = KeyGuard(games.schema)
                self.rules = self.search = None
                return
        if strategy in ("defect-act1", "deep"):
            from .defect_act1 import DefectAct1

            self.defect = DefectAct1(games, model)
            if self.deep:
                self.defect.use_endgame_policy()
            self.keys = KeyGuard(games.schema)
            self.rules = self.search = None
            return
        if strategy == "adaptive":
            self.rules, self.search = specialist(games)
            # Defect already values saved HP and Frost in its state evaluation.
            if games.character in ("silent", "watcher"):
                self.search.hp_cost_scale = 2.0
            self.endgame = specialist(games, ascent=True)
            self.search.adaptive = self.endgame[1].adaptive = True
            if model.forecast is not None:
                from .forecast import FightFeatures

                for planner in (self.search, self.endgame[1]):
                    planner.forecast = model.forecast
                    planner.features = FightFeatures(games.schema)
            return
        if strategy in ("specialist", "ascent"):
            self.rules, self.search = specialist(games, ascent=strategy == "ascent")
            return
        self.rules = (
            Tactics(games.schema, model.character, expedition=strategy == "expedition")
            if strategy in ("rules", "search", "expedition")
            else None
        )
        self.search = TurnSearch(games) if strategy in ("search", "expedition") else None

    @torch.no_grad()
    def actions(self, active):
        obs = self.games.observe()
        choices = self.encode(obs)
        logits, _ = self.model(choices)
        if self.defect:
            from .defect_act1 import confirmed_wins

            wins = confirmed_wins(self.games, active)
            legal = choices.actions >= 0
            openers = torch.from_numpy(wins).gather(1, choices.actions.clamp_min(0)) & legal
        else:
            openers = two_card_wins(self.games, choices, active) if self.assist else None
        picks, _ = choose(logits, choices, self.assist, openers)
        actions = choices.engine_actions(picks)
        if self.defect:
            self.defect.apply(obs, active, wins.any(1), actions)
        elif self.endgame:
            self._adaptive(obs, actions, logits, choices, active, openers)
        else:
            if self.rules:
                self.rules.apply(obs, actions, logits, choices, active)
            if self.search:
                certain = (choices.free_kills | openers).any(1).numpy()
                plans = self.search.plan(active & ~certain)
                planned = plans >= 0
                actions[planned] = plans[planned]
        if self.deep:
            self.deep.apply(obs, active, actions, choices, logits)
        if self.keys is not None:
            self.keys.correct(obs, active, actions, self._choose_again)
        return actions, actions != choices.engine_actions(logits.argmax(1))

    def _choose_again(self, view):
        x = self.encode(view)
        return x.engine_actions(self.model(x)[0].argmax(1))

    def _adaptive(self, obs, actions, logits, choices, active, openers):
        from .route import adjust

        # Ordinary decks need a reliable early game. Save the long-fight
        # evaluations from the Heart runs for Act 2 onward.
        state = obs["scalars"]
        s = self.rules.s
        late = state[:, s["act"]] >= 2
        certain = (choices.free_kills | openers).any(1).numpy()
        for slots, (rules, planner) in (
            (active & ~late, (self.rules, self.search)),
            (active & late, self.endgame),
        ):
            if not slots.any():
                continue
            rules.apply(obs, actions, logits, choices, slots)
            for i in np.flatnonzero(slots & (state[:, s["decision_kind"]] != planner.combat)):
                kind = rules.schema.enums["decision_kind"][state[i, s["decision_kind"]]]
                actions[i] = adjust(rules, obs, i, kind, state[i], actions[i])
            plans = planner.plan(slots & ~certain)
            planned = plans >= 0
            actions[planned] = plans[planned]
            if planner.ascent:
                planner.opening_potions(obs, slots & ~certain, actions)

    def single(self, _obs, _screen):
        actions, _ = self.actions(np.ones(1, dtype=bool))
        return int(actions[0])


def play(model, seed, episodes, start, assist, strategy="auto"):
    return play_indices(model, seed, range(start, start + episodes), assist, strategy)


def play_indices(model, seed, indices, assist, strategy, *, ascension=20):
    """Play each requested index from Neow, including noncontiguous opening samples."""
    episodes = len(indices)
    if not episodes or len(set(indices)) != episodes:
        raise ValueError("Missing or duplicate evaluation indices")
    seeds = [int(eval_seed(seed, i)) for i in indices]
    games = Runs(episodes, seed, seeds, model.character, ascension=ascension)
    if strategy == "auto":
        strategy = "rules" if model.tactical else "basic"
        if model.forecast is not None:
            strategy = "adaptive"
        if model.endgame is not None:
            strategy = "keys"
    player = SmallPolicy(games, model, strategy if assist else "none")
    remaining = np.ones(episodes, dtype=bool)
    corrections = np.zeros(episodes, dtype=int)
    stats = games.schema
    fields = {c.name: c.offset for c in stats["scalars"].columns}
    boss = stats.code("room_symbol", "BOSS")
    combat = stats.code("decision_kind", "COMBAT_TURN")
    boss_hp = np.full(episodes, -1)
    elites = np.zeros(episodes, dtype=int)
    elite_won = stats.col("events", "elite_won")
    keys = [fields[f"{color}_key"] for color in ("ruby", "sapphire", "emerald")]
    records = []
    for _ in range(CONFIG["decision_cap"]):
        obs = games.observe()
        state = obs["scalars"]
        arrived = (
            (state[:, fields["act"]] == 1)
            & (state[:, fields["room_kind"]] == boss)
            & (state[:, fields["decision_kind"]] == combat)
            & (boss_hp < 0)
        )
        boss_hp[arrived] = state[arrived, fields["hp"]]
        actions, changed = player.actions(remaining)
        corrections += changed
        result = games.step(actions)
        elites += result["events"][:, elite_won]
        for i in np.flatnonzero(result["terminated"] & remaining):
            records.append(
                dict(
                    character=model.character,
                    seed=seed,
                    index=indices[int(i)],
                    game_seed=int(seeds[i]),
                    assists=int(corrections[i]),
                    strategy=strategy if assist else "none",
                    elite_wins=int(elites[i]),
                    act1_boss_hp=int(boss_hp[i]) if boss_hp[i] >= 0 else None,
                    keys=int(state[i, keys].sum()),
                    **games.result(i),
                )
            )
            remaining[i] = False
        if not remaining.any():
            return sorted(records, key=lambda r: r["index"])
    raise RuntimeError("Some evaluation games did not finish")


def summarize(records):
    total = len(records)
    hearts = sum(r["heart_killed"] for r in records)
    floors = [r["floor"] for r in records]
    acts = [sum(r["act"] >= act for r in records) for act in (2, 3, 4)]
    outcomes = Counter(r["outcome"] for r in records)
    return (
        f"Heart {hearts}/{total} ({hearts / total:.1%}) | "
        f"floor mean {np.mean(floors):.2f}, max {max(floors)} | "
        f"reached Acts 2/3/4: {acts[0]}/{acts[1]}/{acts[2]} | "
        f"outcomes {dict(sorted(outcomes.items()))}"
    )


def score(model, seed, episodes, start, assist=True, strategy="auto", batch_size=100):
    records = []
    for offset in range(0, episodes, batch_size):
        records.extend(
            play(model, seed, min(batch_size, episodes - offset), start + offset, assist, strategy)
        )
    return records


def evaluate(
    paths, output, seed, episodes, start, assist, character=DEFAULT, strategy="auto", batch_size=100
):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = None
        for path in paths:
            model = Student.load(path, character)
            records = score(model, seed, episodes, start, assist, strategy, batch_size)
            print(f"{path.name} | {summarize(records)}", flush=True)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=["model", "assist", *records[0]])
                writer.writeheader()
            writer.writerows(dict(model=str(path), assist=assist, **r) for r in records)
