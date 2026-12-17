"""Replay Ironclad losses and test public alternatives on the same episode.

The intervention time is chosen retrospectively. The turn search only sees a
public observation and resampled futures. The original world scores its moves.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env import layout, vocab_names
from sts_env._native import EnvEpisode

from ..cli import positive
from . import heart
from .environment import CONFIG, Runs
from .rescue import DEFEND, END, INVINCIBLE, Rescue
from .student import LAYOUT
from .teacher import prepare
from .turn import TurnSearch

V = {k: ("", *names) for k, names in vocab_names().items()}
MODEL = Path("models/a20/transfer.npz")
SOURCE = Path("experiments/ironclad/losses/records.jsonl.gz")


def describe(obs, a):
    verb = layout.VERBS[LAYOUT["verb"][a]]
    row = LAYOUT["src_row"][a]
    target = LAYOUT["tgt_row"][a]
    if verb in ("PLAY", "SELECT_CARD"):
        card = obs["cards"][row]
        verb = V["card"][card[0]] + ("+" if card[4] else "")
    elif verb == "USE_POTION":
        verb = V["potion"][obs["potions"][row, 1]]
    if target >= 0:
        verb += ">" + V["monster"][obs["monsters"][target, 0]]
    return verb


def forecast(obs, schema, when):
    """Only show certain public moves. Do not treat expected damage as a promise."""
    if obs["scalars"][schema.col("scalars", "runic_dome")]:
        return ""
    return ", ".join(
        f"{V['move'][r[0]]} {r[5]}x{r[6]}"
        for r in obs["intents"]
        if r[0] and r[2] == schema.code("intent_when", when) and r[3] == 10000
    )


def restore(game, episode):
    game.env.load_episode(0, episode)
    for k, value in episode.observation().items():
        game.observe()[k][:] = value


def snapshot(game):
    return {k: v[0] for k, v in game.observe().items()}


def alternatives(obs, actions, schema):
    """Find explicit passes with playable Defend, and plays after Heart's damage cap."""
    s = obs["scalars"]

    def col(k):
        return s[:, schema.col("scalars", k)]

    combat = (col("decision_kind") == schema.code("decision_kind", "COMBAT_TURN")) & ~col(
        "runic_dome"
    ).astype(bool)
    playable = obs["mask"][:, layout.PLAY_BASE : layout.USE_POTION_BASE].reshape(len(s), 10, 7)
    defend = (obs["cards"][:, :10, 0] == DEFEND) & playable.any(-1)
    gap = col("incoming_max") > col("block")
    out = {}
    for i in np.flatnonzero(combat & (actions == END) & gap & defend.any(1)):
        cards = np.flatnonzero(defend[i])
        slot = cards[obs["cards"][i, cards, schema.col("cards", "block")].argmax()]
        a = layout.PLAY_BASE + slot * 7 + playable[i, slot].argmax()
        out[int(i)] = ("defend", int(a))
    p = obs["powers"]
    capped = ((p[:, :, 1] == INVINCIBLE) & (p[:, :, 2] == 0)).any(1)
    for i in np.flatnonzero(combat & capped & (actions != END) & obs["mask"][:, END].astype(bool)):
        if layout.PLAY_BASE <= actions[i] < layout.USE_POTION_BASE:
            out[int(i)] = ("cap", END)
    return out


def check_turn(game, episode, record, obs, i, kind, alt, rescue):
    """Compare through the next player turn. No favourable hidden branch selection."""
    restore(game, episode)
    schema = game.schema
    state = obs["scalars"]
    turn = schema.col("scalars", "turn")
    hp = schema.col("scalars", "hp")
    floor = schema.col("scalars", "floor")
    orig = record["actions"]
    next_turn = np.flatnonzero(
        (state[i + 1 :, turn] != state[i, turn]) | (state[i + 1 :, floor] != state[i, floor])
    )
    j = i + 1 + int(next_turn[0]) if len(next_turn) else len(state)
    same_fight = (
        j < len(state)
        and state[j, floor] == state[i, floor]
        and state[j, turn] == state[i, turn] + 1
    )
    fatal = j == len(state) and record["outcome"] == "DEATH"
    if not (same_fight or fatal):
        return None
    before = int(state[j, hp]) if j < len(state) else record["hp"]
    start = {k: v[i] for k, v in obs.items()}
    advised = kind == "defend" and rescue.defend(snapshot(game)) == alt
    chosen = [alt]
    step = game.step([alt])

    def did(k):
        return int(step["events"][0, schema.col("events", k)])

    if (
        kind == "defend"
        and not step["terminated"][0]
        and not did("turns_ended")
        and not did("combat_won")
        and step["mask"][0, END]
    ):
        chosen.append(END)
        step = game.step([END])
    if step["terminated"][0]:
        result = game.result(0)
        if result["outcome"] != "DEATH":
            return None
        after = result["hp"]
    else:
        if (
            not did("turns_ended")
            or did("combat_won")
            or step["scalars"][0, turn] != state[i, turn] + 1
            or step["scalars"][0, floor] != state[i, floor]
        ):
            return None
        after = int(step["scalars"][0, hp])
    return {
        "kind": kind,
        "step": int(i),
        "floor": int(state[i, floor]),
        "turn": int(state[i, turn]),
        "hp": int(state[i, hp]),
        "block": int(state[i, schema.col("scalars", "block")]),
        "now": forecast(start, schema, "NOW"),
        "next": forecast(start, schema, "NEXT"),
        "old": describe(start, orig[i]),
        "new": describe(start, alt),
        "original_hp": before,
        "alternative_hp": after,
        "gain": after - before,
        "fatal": fatal,
        "advised": advised,
        "actions": chosen,
    }


def branch(game, episode, record, i, name, planner, first_action=None, first_turn=None):
    """Play from the given prefix until the fight is over. Return a replayable suffix."""
    restore(game, episode)
    schema = game.schema
    original = record["actions"]
    first = None
    turn_col = schema.col("scalars", "turn")
    hp_col = schema.col("scalars", "hp")
    screen = schema.col("scalars", "decision_kind")
    events = {c.name: c.offset for c in schema["events"].columns}
    path = []
    initial_turn = int(snapshot(game)["scalars"][turn_col])
    for _ in range(min(140, CONFIG["decision_cap"] - i)):
        obs = snapshot(game)
        state = obs["scalars"]
        if first_action is not None:
            a = first_action if not path else heart.select(obs, int(state[screen]))
        else:
            search = first_turn if first_turn and state[turn_col] == initial_turn else planner
            a = int(search.plan(np.array([True]))[0])
        if a < 0:
            legal = np.flatnonzero(obs["mask"])
            # No model calls on a hidden draw. On secondary selection screens
            # resolve the choice deterministically using only the legal mask.
            a = int(legal[0])
        pos = i + len(path)
        if first is None and pos < len(original) and a != original[pos]:
            first = {
                "step": pos,
                "turn": int(state[turn_col]),
                "hp": int(state[hp_col]),
                "block": int(state[schema.col("scalars", "block")]),
                "old": describe(obs, original[pos]),
                "new": describe(obs, a),
                "now": forecast(obs, schema, "NOW"),
                "next": forecast(obs, schema, "NEXT"),
                "screen": schema.enums["decision_kind"][state[screen]],
            }
        path.append(a)
        result = game.step([a])
        ev = result["events"][0]
        done = bool(result["terminated"][0])
        if ev[events["combat_won"]] or ev[events["escaped"]] or done:
            end = game.result(0) if done else None
            return {
                "name": name,
                "start": i,
                "first": first,
                "actions": path,
                "won": bool(ev[events["combat_won"]]) or bool(end and end["heart_killed"]),
                "heart": bool(end and end["heart_killed"]),
                "hp": end["hp"] if done else int(result["scalars"][0, hp_col]),
                "result": end["outcome"]
                if done
                else ("ESCAPE" if ev[events["escaped"]] else "WIN"),
            }
    return {
        "name": name,
        "start": i,
        "first": first,
        "actions": path,
        "won": False,
        "heart": False,
        "hp": None,
        "result": "LIMIT",
    }


def review(record):
    heart.replay(record)
    game = Runs(1, record["seed"])
    schema = game.schema
    obs = heart.trace_ironclad(
        record, schema, ["intents", "cards", "monsters", "powers", "potions"]
    )
    actions = np.array(record["actions"])
    state = obs["scalars"]
    turns = state[:, schema.col("scalars", "turn")]
    final = state[:, schema.col("scalars", "floor")] == state[-1, schema.col("scalars", "floor")]
    combat = state[:, schema.col("scalars", "decision_kind")] == schema.code(
        "decision_kind", "COMBAT_TURN"
    )
    tests = alternatives(obs, actions, schema)
    starts = {}
    last = int(turns[-1])
    if record["outcome"] == "DEATH" and last > 0:
        for t, name in ((last, "last"), (last - 1, "prior")):
            indices = np.flatnonzero(final & combat & (turns == t))
            if len(indices):
                starts[int(indices[0])] = name
    episode = EnvEpisode(CONFIG, record["game_seed"])
    saved = []
    branches = []
    planner = TurnSearch(game, width=8, depth=10)
    rescue = Rescue(game, heart.select)
    patterns = rescue.planner
    attacks = patterns.attacks(obs).any(1)
    for i, a in enumerate(actions):
        if i in tests:
            detail = check_turn(game, episode, record, obs, i, *tests[i], rescue)
            if detail is not None:
                saved.append(detail)
        if i in starts:
            branches.append(branch(game, episode, record, i, starts[i], planner))
            if starts[i] == "prior" and attacks[i]:
                branches.append(
                    branch(game, episode, record, i, "pattern", planner, first_turn=patterns)
                )
        episode.step(int(a))
    if not episode.done or episode.truncated:
        raise ValueError("Replay mismatch")
    missing = [
        k
        for k in ("ruby", "sapphire", "emerald")
        if not state[-1, schema.col("scalars", k + "_key")]
    ]
    return {
        "index": record["index"],
        "last": record["last_encounter"],
        "act": record["act"],
        "floor": record["floor"],
        "outcome": record["outcome"],
        "missing": missing,
        "turn": last,
        "changes": saved,
        "branches": branches,
    }


def isolate(record, step, action, name):
    """Replace a single action, immediately handing control back to the frozen model."""
    game = Runs(1, record["seed"])
    episode = EnvEpisode(CONFIG, record["game_seed"])
    for a in record["actions"][:step]:
        episode.step(a)
    restore(game, episode)
    obs = snapshot(game)
    pick = heart.select(obs, int(obs["scalars"][game.schema.col("scalars", "decision_kind")]))
    trial = branch(game, episode, record, step, name, None, action)
    trial["original_reproduced"] = pick == record["actions"][step]
    return trial


def finish(record, solution):
    """Replay the prefix and the winning fight, then resume the baseline after Shield and Spear."""
    actions = record["actions"][: solution["start"]] + solution["actions"]
    moves = iter(actions)

    def play(obs, screen):
        move = next(moves, None)
        if move is None:
            if solution["heart"]:
                raise ValueError("Incomplete Heart solution")
            return heart.select(obs, screen)
        return move

    result = heart.run(record["seed"], record["index"], play)
    if result["actions"][: len(actions)] != actions or (
        solution["heart"] and (not result["heart_killed"] or result["hp"] != solution["hp"])
    ):
        raise ValueError("Solution mismatch")
    heart.replay(result)
    return dict(
        result,
        model_sha256=record["model_sha256"],
        strategy="intervention",
        intervention={
            "method": solution["name"],
            "start": solution["start"],
            "first": solution["first"],
        },
    )


def analyze(record):
    row = review(record)
    trials = {}
    for b in row["branches"]:
        if b["won"]:
            step = b["first"]["step"]
            trials.setdefault((step, b["actions"][step - b["start"]]), "single_" + b["name"])
    for c in row["changes"]:
        if c["floor"] == row["floor"] and c["gain"] > 0 and row["outcome"] == "DEATH":
            trials.setdefault((c["step"], c["actions"][0]), "single_" + c["kind"])
    row["singles"] = [isolate(record, i, a, name) for (i, a), name in trials.items()]
    completions = []
    seen = set()
    for b in row["singles"] + row["branches"]:
        if b["heart"] or (b["won"] and row["last"] == "Shield and Spear"):
            path = tuple(record["actions"][: b["start"]] + b["actions"])
            if path not in seen:
                seen.add(path)
                completions.append(finish(record, b))
    row["completions"] = [
        {
            "method": r["intervention"]["method"],
            "heart": r["heart_killed"],
            "hp": r["hp"],
            "outcome": r["outcome"],
        }
        for r in completions
    ]
    return row, next((r for r in completions if r["heart_killed"]), None)


def save(rows, output):
    output.mkdir(exist_ok=True, parents=True)

    def write_csv(path, data):
        with path.open("w", newline="") as f:
            if data:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)

    summary = []
    changes = []
    with (
        (output / "branches.jsonl").open("w") as paths,
        (output / "hearts.jsonl").open("w") as wins,
    ):
        for r, success in rows:
            if success:
                print(json.dumps(success, separators=(",", ":")), file=wins)
            for c in r["changes"]:
                changes.append({"index": r["index"], **c})
            values = {b["name"]: int(b["won"]) for b in r["branches"]}
            summary.append(
                {
                    "index": r["index"],
                    "last": r["last"],
                    "act": r["act"],
                    "floor": r["floor"],
                    "outcome": r["outcome"],
                    "missing": " ".join(r["missing"]),
                    "turn": r["turn"],
                    "last_win": values.get("last", ""),
                    "prior_win": values.get("prior", ""),
                    "pattern_win": values.get("pattern", ""),
                    "single_tested": len(r["singles"]),
                    "single_win": int(any(b["won"] for b in r["singles"])),
                    "heart": int(bool(success)),
                    "hp_gains": sum(c["gain"] > 0 for c in r["changes"]),
                }
            )
            print(
                json.dumps({k: v for k, v in r.items() if k != "changes"}, separators=(",", ":")),
                file=paths,
            )
    write_csv(output / "losses.csv", summary)
    write_csv(output / "turns.csv", changes)
    print(
        f"{len(summary)} reviewed, {sum(r['single_win'] for r in summary)} single-action wins, "
        f"{sum(r['heart'] for r in summary)} Heart kills"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    parser.add_argument("--records", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=positive, default=2)
    parser.add_argument("--output", type=Path, default=Path("runs/a20/losses"))
    args = parser.parse_args()
    records = heart.read_records([args.records], MODEL, 2026, character="ironclad")
    if any(r["heart_killed"] or r.get("strategy", "none") != "none" for r in records):
        raise ValueError("Only unassisted Ironclad losses are supported")
    prepare(args.teacher, "ironclad")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=heart._init,
        initargs=(args.teacher, MODEL, "ironclad"),
    ) as pool:
        save(pool.map(analyze, records), args.output)


if __name__ == "__main__":
    main()
