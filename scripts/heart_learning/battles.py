"""Reconstruct entrances from Neow, then play and independently replay each arm."""

import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
from sts_env import replay_episodes

from scripts.model_versions import MODELS
from scripts.verify_watcher_lines import replay
from scripts.watcher_archive import trace
from stsbot.a20 import heart
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.heart_value import HeartPlayer, ValueModel, threatened_stance
from stsbot.a20.review import restore, snapshot

TEACHER = Path("runs/a20/teacher")


def phase(turn):
    return "opening" if turn <= 3 else "middle" if turn <= 6 else "finish"


class Battles:
    def __init__(self, character):
        self.game = Runs(1, 2026, character=character)
        self.s = {c.name: c.offset for c in self.game.schema["scalars"].columns}
        heart._init(TEACHER, MODELS[character], character)
        strategy = "survival" if character == "ironclad" else "keys"
        self.base = heart.for_game(self.game, strategy)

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
        player = HeartPlayer(game, self.base, model)
        moves = []
        overflows = 0
        hp4 = boss4 = None
        started = time.perf_counter()
        while True:
            obs = snapshot(game)
            state = obs["scalars"]
            if state[s["floor"]] != 56:
                raise ValueError("Expected a Heart decision")
            if state[s["obs_overflow"]]:
                overflows += 1
            turn = int(state[s["turn"]])
            if turn >= 4 and hp4 is None:
                hp4 = int(state[s["hp"]])
                boss4 = int(obs["monsters"][:, 3].sum())
            action = player(obs, int(state[s["decision_kind"]]))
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
            "nodes": player.nodes,
            "calls": len(moves),
            "fallback": player.fallback,
            **({"wide_calls": player.beam.wide_calls} if model and player.beam.wide_calls else {}),
            **({"reserved": player.beam.reserved} if model and player.beam.reserved else {}),
            **({"preserved": player.preserved} if player.preserved else {}),
            **({"overflow_calls": overflows} if overflows else {}),
            **(
                {"assist_calls": player.assist_calls, "failure_checks": player.failure_checks}
                if player.assist_calls or player.failure_checks
                else {}
            ),
            "seconds": round(time.perf_counter() - started, 6),
        }
        replay(game, entry, moves, "public", stats)
        return {"moves": moves, "stats": stats}


def setup(character="watcher"):
    global battles
    torch.set_num_threads(1)
    battles = Battles(character)


def executor(workers, character):
    """Keep a single worker in this CLI process to avoid a second PyTorch runtime.

    Each command processes one character at a time. Concurrent workers require
    independent native games and process-local policy bindings.
    """
    pool = ThreadPoolExecutor if workers == 1 else ProcessPoolExecutor
    return pool(workers, initializer=setup, initargs=(character,))


def stance_history(job):
    """Count only warnings visible to the player, including at the final decision."""
    source, arm = job
    state, _ = battles.entrance(source)
    moves = arm["moves"]
    if not moves:
        raise ValueError("Missing decisions during loss diagnosis")
    warnings = [0, 0, 0, 0]
    for i, move in enumerate(moves, 1):
        warning = threatened_stance(state.observation()["scalars"][0])
        if warning is not None:
            warnings[warning] += 1
        if bool(state.step(move)) != (i == len(moves)):
            raise ValueError("Different terminal action during loss diagnosis")
    return bool(arm["stats"]["win"]), len(moves), warnings, warning


def warning_history(job):
    won, calls, warnings, last = stance_history(job)
    return won, calls, warnings[2], last == 2


def compare(job):
    source, records = job
    entry, _ = battles.entrance(source)
    return {
        "seed": source["seed"],
        "index": source["index"],
        "arms": [battles.play(entry, ValueModel.load(r) if r else None) for r in records],
    }
