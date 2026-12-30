"""Post-run diagnostics on the archived Silent Heart starts. Never called by the copilot."""

import argparse
import gzip
import json
from pathlib import Path

from scripts.ascension_replay import HEART
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.copilot_view import action_name
from stsbot.a20.environment import Runs
from stsbot.a20.heart_beam import HeartBeam, V


class Defense(HeartBeam):
    """Use the same HP, power and poison preferences for the two search modes."""

    characters = ("silent",)

    def __init__(self, game):
        super().__init__(game, "deep")
        self.hp = game.schema.col("scalars", "hp")
        player = {
            "After Image": 50,
            "Noxious Fumes": 38,
            "Thorns": 25,
            "Wraith Form v2": 25,
            "Strength": 14,
            "Dexterity": 26,
            "IntangiblePlayer": 85,
            "Accuracy": 20,
            "Envenom": 43,
            "Infinite Blades": 25,
        }
        enemy = {"Poison": 8, "Strength": -18}
        for owner, values in enumerate((player, enemy)):
            for name, weight in values.items():
                self.weights[owner, V["power"].index(name)] = weight

    def _values(self, out):
        score, partial, incoming = super()._values(out)
        hp = out["scalars"][:, self.hp]
        return score + 11 * hp, partial + 8 * hp - 6 * incoming, incoming


def start_game(row, start):
    game = Runs(1, row["seed"], [int(row["game_seed"])], "silent", ascension=20)
    monster = game.schema.col("monsters", "monster_id")
    for i, action in enumerate(row["actions"][:start]):
        if HEART in game.observe()["monsters"][0, :, monster]:
            raise ValueError(f"Late Heart start at {i}")
        if game.step([action])["terminated"][0]:
            raise ValueError("Unexpected early termination")
    if HEART not in game.observe()["monsters"][0, :, monster]:
        raise ValueError("Missing Heart at checkpoint")
    return game


def fight(game, line=None):
    rank = Defense(game)
    turn = game.schema.col("scalars", "turn")
    turns, actions = [], []
    while True:
        obs = {k: v[0] for k, v in game.observe().items()}
        # choose() creates shared synthetic shuffles, never the actual draw order.
        action = rank.choose() if line is None else line[len(actions)]
        if action is None or not obs["mask"][action]:
            raise ValueError("No legal Heart suggestion")
        t = int(obs["scalars"][turn])
        if not turns or t != turns[-1]["turn"]:
            turns.append({"turn": t, "hp": int(obs["scalars"][rank.hp]), "actions": []})
        turns[-1]["actions"].append(action_name(obs, game.schema, action))
        actions.append(action)
        if game.step([action])["terminated"][0]:
            break
    if line is not None and actions != line:
        raise ValueError("Unused Heart actions")
    return {"line": actions, "turns": turns, "result": game.result(0)}


def witnessed(row, start):
    # Offline only. Pool roots in RecordedLines use the actual hidden state.
    for width in (200, 300):
        game = start_game(row, start)
        search = RecordedLines(game, width=width, carry=width // 2, depth=24, rank=Defense(game))
        search.max_children = 5000
        line = search.finish(20)
        if line:
            check = fight(start_game(row, start), line)
            if not check["result"]["heart_killed"]:
                raise ValueError("Recorded line did not defeat the Heart")
            return dict(check, width=width)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    starts = {
        r["index"]: r["heart"]["step"]
        for r in json.loads((args.folder / "act4.json").read_bytes())
        if r["variant"] == "deck" and "heart" in r
    }
    records = []
    with gzip.open(args.folder / "deck.jsonl.gz", "rt", encoding="utf8") as f:
        for row in map(json.loads, f):
            index = row["index"]
            if index not in starts:
                continue
            start = starts.pop(index)
            public = fight(start_game(row, start))
            oracle = witnessed(row, start)
            print(index, public["result"]["outcome"], "recorded win", bool(oracle), flush=True)
            records.append({"index": index, "start": start, "public": public, "recorded": oracle})
    if starts:
        raise ValueError("Missing recorded games")
    (args.folder / "heart.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
