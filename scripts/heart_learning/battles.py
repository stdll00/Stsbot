"""Reconstruct entrances from Neow, then play and independently replay each arm."""

import time

import torch
from sts_env import replay_episodes

from scripts.verify_watcher_lines import replay
from scripts.watcher_archive import trace
from scripts.watcher_lines import MODEL, pulse_policy
from stsbot.a20 import heart
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.heart_value import LearnedBeam, ValueModel
from stsbot.a20.review import restore, snapshot


def phase(turn):
    return "opening" if turn <= 3 else "middle" if turn <= 6 else "finish"


class Battles:
    def __init__(self, character):
        self.game = Runs(1, 2026, character=character)
        self.s = {c.name: c.offset for c in self.game.schema["scalars"].columns}
        if character == "watcher":
            heart._init(None, MODEL, character)
            self.fallback = pulse_policy(self.game)

    def entrance(self, source):
        moves = source["baseline"]
        seed = int(source["seed"])
        game = self.game
        result = trace(game.schema, seed, moves, character=game.character)
        if result is None:
            raise ValueError("Missing Heart decision")
        start, hp, won = result
        if "outcome" in source and (
            won != (source["outcome"] == "VICTORY") or source["floor"] != 56 + int(won)
        ):
            raise ValueError("Different baseline outcome")
        (entry,), _ = replay_episodes(
            config_for(game.character), [seed], moves, [0, len(moves)], [start], num_threads=1
        )
        state = entry.observation()["scalars"][0]
        if (state[self.s["floor"]], state[self.s["turn"]], state[self.s["hp"]]) != (56, 1, hp):
            raise ValueError("Different Heart entrance")
        return entry, moves[start:]

    @torch.inference_mode()
    def play(self, entry, model):
        game, s = self.game, self.s
        restore(game, entry)
        beam = LearnedBeam(game, model) if model else HeartBeam(game, "deep")
        moves = []
        hp4 = boss4 = None
        fallback = 0
        started = time.perf_counter()
        while True:
            obs = snapshot(game)
            state = obs["scalars"]
            if state[s["floor"]] != 56 or state[s["obs_overflow"]]:
                raise ValueError("Incomplete Heart decision")
            turn = int(state[s["turn"]])
            if turn >= 4 and hp4 is None:
                hp4 = int(state[s["hp"]])
                boss4 = int(obs["monsters"][:, 3].sum())
            if model is None:
                beam.turns = 4 - turn if turn <= 3 else 2
            action = beam.choose()
            if action is None:
                fallback += 1
                action = self.fallback(obs, int(state[s["decision_kind"]]))
            if not obs["mask"][action] or game.env.pool_live:
                raise ValueError("Invalid live policy decision")
            moves.append(int(action))
            if game.step([action])["terminated"][0]:
                break
        result = game.result(0)
        stats = {
            "win": result["heart_killed"],
            "hp4": hp4,
            "boss4": boss4,
            "end_turn": turn,
            "end_hp": result["hp"],
            "nodes": beam.nodes,
            "calls": len(moves),
            "fallback": fallback,
            "seconds": round(time.perf_counter() - started, 6),
        }
        replay(game, entry, moves, "public", stats)
        return {"moves": moves, "stats": stats}


def setup(character="watcher"):
    global battles
    torch.set_num_threads(1)
    battles = Battles(character)


def compare(job):
    source, records = job
    entry, _ = battles.entrance(source)
    return {
        "seed": source["seed"],
        "index": source["index"],
        "arms": [battles.play(entry, ValueModel.load(r) if r else None) for r in records],
    }
