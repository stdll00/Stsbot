"""Extract public deck, relic and potion snapshots for the paired A20H Heart runs."""

import gzip
import json

from scripts.eval_silent_heart import DATA
from scripts.silent_deck_cases import profile
from stsbot.a20.environment import Runs
from stsbot.a20.silent_deck import SilentDeck


def records(arm):
    with gzip.open(DATA / f"{arm}.jsonl.gz", "rt", encoding="utf8") as f:
        yield from map(json.loads, f)


def decks():
    schema = Runs(1, 2026, character="silent").schema
    deck = SilentDeck(schema)
    for base, heart in zip(records("base"), records("heart"), strict=True):
        if base["game_seed"] != heart["game_seed"]:
            raise ValueError("Mismatched game seeds")
        snapshot = profile(dict(heart, variant="heart"), schema, deck)["heart"]
        if snapshot["step"] != heart["start"] or snapshot["hp"] != heart["heart_start_hp"]:
            raise ValueError("Inconsistent Heart entry")
        yield {
            **{k: heart[k] for k in ("cohort", "index", "seed", "game_seed")},
            "base_killed": base["heart_killed"],
            "heart_killed": heart["heart_killed"],
            "hp_left": heart["hp"],
            **snapshot,
        }


if __name__ == "__main__":
    (DATA / "decks.json").write_text(
        json.dumps(list(decks()), indent=2) + "\n", encoding="utf8", newline="\n"
    )
