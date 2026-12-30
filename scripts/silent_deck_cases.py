"""Recover Act IV decks and check the reasons behind all Silent deck proposals."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sts_env import replay_games, vocab_names

from scripts.ascension_replay import HEART
from scripts.silent_forecast import Run
from scripts.verify_silent_deck import triples
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.silent_deck import SilentDeck
from stsbot.a20.tactics import CARDS

CONFIG = config_for("silent", ascension=20)
POTIONS = ("", *vocab_names()["potion"])


def inputs(row):
    return CONFIG, [int(row["game_seed"])], row["actions"], [0, len(row["actions"])]


def check_edits(row, deck):
    edits = row["deck_edits"]
    if not edits:
        return
    run = Run(row["index"], int(row["game_seed"]))
    for edit in edits:
        step = edit["step"]
        run.actions.extend(row["actions"][run.offset : step])
        obs = {k: v[0] for k, v in run.snapshot().observation().items()}
        actual = deck.review(obs, edit["prior"])
        if (
            not actual
            or edit != dict(step=step, **actual)
            or row["actions"][step] != actual["proposal"]
        ):
            raise ValueError(f"Deck edit mismatch at {row['index']}/{step}")


def profile(row, schema, deck):
    """The combat observation hides the master deck. Read its last complete public view."""
    fields = ("scalars", "cards", "relics", "monsters", "potions", "mask")
    obs = schema.alloc_rows(len(row["actions"]), fields)
    result = replay_games(*inputs(row), None, obs, num_threads=1)
    if result["status"][0] or not result["terminated"][0]:
        raise ValueError(f"Incomplete replay at {row['index']}")
    states, s = obs["scalars"], deck.s
    ids = obs["monsters"][:, :, schema.col("monsters", "monster_id")]
    overview = {key: row[key] for key in ("variant", "index", "game_seed", "floor", "outcome")}
    for room, enemies in (
        ("shield_spear", (states[:, s["floor"]] == 55) & (ids > 0).any(1)),
        ("heart", (ids == HEART).any(1)),
    ):
        if not enemies.any():
            continue
        start = int(np.flatnonzero(enemies)[0])
        view = deck.view.deck
        for step in range(start - 1, -1, -1):
            if (obs["cards"][step, :, 1] == view.deck).any():
                break
        cards = Counter()
        for card in obs["cards"][step]:
            if card[1] == view.deck:
                name = CARDS[card[0]] + ("+" if card[view.up] else "")
                cards[name] += int(card[view.count])
        if not cards or sum(cards.values()) != states[start, s["deck_size"]]:
            raise ValueError(f"Incomplete deck at {row['index']}/{start}")
        overview[room] = {
            "step": start,
            "hp": int(states[start, s["hp"]]),
            "max_hp": int(states[start, s["max_hp"]]),
            "potions": [
                POTIONS[p]
                for p in obs["potions"][start, :, schema.col("potions", "potion_id")]
                if p
            ],
            "relics": view.describe(obs, start)["relics"],
            "cards": dict(sorted(cards.items())),
        }
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    schema = Runs(1, 2026, character="silent").schema
    deck = SilentDeck(schema)
    profiles, changes = [], Counter()
    for group in triples(args.folder):
        row = group["deck"]
        check_edits(row, deck)
        changes.update(edit["reason"] for edit in row["deck_edits"])
        for arm in group.values():
            if arm["act"] == 4:
                profiles.append(profile(arm, schema, deck))
    print(len(profiles), "Act IV profiles,", changes.total(), "verified edits", changes)
    (args.folder / "act4.json").write_text(
        json.dumps(profiles, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
